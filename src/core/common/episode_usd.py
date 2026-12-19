"""Resolve recorded USD layers against the assets installed by the reader."""
import hashlib
import os
from pathlib import Path, PurePosixPath
import tempfile


class EpisodeUsdAssets:
    """Keep USD asset identifiers relative to the episode or a named asset root."""

    asset_directory = '_assets'

    def __init__(self, episode, roots):
        self.episode = Path(episode).resolve()
        self.roots = {name: Path(root).expanduser().resolve() for name, root in roots.items()}

    def legacy_path(self, path):
        """Map an old absolute asset path, or return None for an unknown layout."""
        return None

    def resolve(self, value):
        path = PurePosixPath(value)
        if path.is_absolute():
            native = Path(value).resolve()
            if native.is_relative_to(self.episode) or any(
                native.is_relative_to(root) for root in self.roots.values()
            ):
                target = native
            else:
                target = self.legacy_path(path)
        elif path.parts and path.parts[0] == self.asset_directory:
            if len(path.parts) < 3 or path.parts[1] not in self.roots:
                raise ValueError(f'Unknown episode asset root: {value}')
            target = self.roots[path.parts[1]] / Path(*path.parts[2:])
        else:
            target = self.episode / Path(*path.parts)
        if target is None or not target.is_file():
            raise FileNotFoundError(f'Cannot resolve USD asset {value!r} (looked for {target})')
        target = target.resolve()
        if not any(target.is_relative_to(root) for root in (self.episode, *self.roots.values())):
            raise ValueError(f'USD asset is outside the configured roots: {target}')
        return target

    def identifier(self, value):
        target = self.resolve(value)
        if target.is_relative_to(self.episode):
            return './' + target.relative_to(self.episode).as_posix()
        for name, root in self.roots.items():
            if target.is_relative_to(root):
                relative = target.relative_to(root).as_posix()
                return f'./{self.asset_directory}/{name}/{relative}'
        raise ValueError(f'USD asset is outside the configured roots: {target}')

    @staticmethod
    def _rewrite(source, target, transform):
        from pxr import Sdf, UsdUtils

        layer = Sdf.Layer.OpenAsAnonymous(str(source))
        if not layer:
            raise ValueError(f'Cannot read USD layer: {source}')
        UsdUtils.ModifyAssetPaths(layer, transform)
        if not layer.Export(str(target)):
            raise OSError(f'Cannot export USD layer: {target}')

    def make_portable(self, filename):
        """Rewrite a newly collected layer before recording its checksum."""
        path = self.episode / filename
        with tempfile.TemporaryDirectory(dir=self.episode) as staging:
            target = Path(staging) / filename
            self._rewrite(path, target, self.identifier)
            target.replace(path)

    def verify_asset(self, value, expected_sha256):
        target = self.resolve(value)
        with target.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected_sha256:
            raise ValueError(f'Asset differs from the recording: {value} -> {target}')

    def prepare(self, output, layers):
        """Compose the saved root and overlays in a separate directory."""
        from pxr import Sdf

        output = Path(output).resolve()
        if output.is_relative_to(self.episode):
            raise ValueError('Place the prepared scene outside the source episode')
        output.mkdir()

        def local_reference(value):
            relative = os.path.relpath(self.resolve(value), output)
            return relative if relative.startswith('../') else './' + relative

        try:
            for name in layers:
                self._rewrite(self.episode / name, output / name, local_reference)
            base = Sdf.Layer.FindOrOpen(str(output / layers[-1]))
            scene = Sdf.Layer.CreateNew(str(output / 'scene.usda'))
            scene.subLayerPaths = ['./' + name for name in layers]
            for key in ('upAxis', 'metersPerUnit', 'startTimeCode', 'endTimeCode',
                        'timeCodesPerSecond', 'framesPerSecond', 'defaultPrim'):
                if base.pseudoRoot.HasInfo(key):
                    scene.pseudoRoot.SetInfo(key, base.pseudoRoot.GetInfo(key))
            if not scene.Save():
                raise OSError(f'Cannot save scene: {scene.identifier}')
        except BaseException:
            for name in (*layers, 'scene.usda'):
                (output / name).unlink(missing_ok=True)
            output.rmdir()
            raise
        return output / 'scene.usda'
