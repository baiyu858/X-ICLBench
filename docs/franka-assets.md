# Franka task assets

Task-local resources live under `src/tasks/<task>/assets/`. Franka collector
code lives under `collection_tools/franka/`. The asset manifests record files
or catalog references and checksums where available. Shared RoboDojo assets
use the installation asset root (`ROBODOJO_ASSET_ROOT`). Isaac Sim supplies
standard material libraries.

This inventory records model files and dependencies used by the selected
collectors. Each of26 active tasks passed one fresh Clean and one fresh Hard
sample, including synchronized data and video verification. The verified case numbers and frame counts are listed in
[the source inventory](franka-sources.md#current-validated-examples).

| Task | Local models | Coverage |
| --- | --- | --- |
| [ICL001_pick_place_block](../src/tasks/ICL001_pick_place_block/assets/) | Present | Existing task model files present. |
| [ICL002_hanging_mug](../src/tasks/ICL002_hanging_mug/assets/) | Present | Existing task model files present. |
| [ICL003_stack_blocks_three](../src/tasks/ICL003_stack_blocks_three/assets/) | Shared catalog | Shared RoboDojo blocks in the registered Clean sample. See the runtime manifest. |
| [ICL005_beat_block_hammer](../src/tasks/ICL005_beat_block_hammer/assets/) | Present | Existing task model files present. |
| [ICL010_place_dual_shoes](../src/tasks/ICL010_place_dual_shoes/assets/) | Present | Left and right shoes with base-color texture. |
| [ICL011_plug_in_charger](../src/tasks/ICL011_plug_in_charger/assets/) | Present | Existing task model files present. |
| [ICL012_insert_tubes](../src/tasks/ICL012_insert_tubes/assets/) | Present | Existing task model files present. |
| [ICL013_insert_key_turn](../src/tasks/ICL013_insert_key_turn/assets/) | Present | Existing task model files present. |
| [ICL014_fasten_screws](../src/tasks/ICL014_fasten_screws/assets/) | Present | Five nut variants and five bolt variants with metadata. The selected collector restores its pinned delivery dependencies from the configured bundle. |
| [ICL016_unscrew_bottle_cap](../src/tasks/ICL016_unscrew_bottle_cap/assets/) | Present | Bottle body and cap from matching Clean and Hard samples. Both selected split samples passed physical collection and artifact verification. |
| [ICL017_clamp_pick_place](../src/tasks/ICL017_clamp_pick_place/assets/) | Present | Red articulated tongs and wood block from the accepted v39 setup. |
| [ICL018_open_close_laptop](../src/tasks/ICL018_open_close_laptop/assets/) | Present | Closed-lid antislip laptop with textures and recovered link collision bounds. Clean000 and Hard005 passed physical collection and artifact verification. |
| [ICL020_press_button_sequence](../src/tasks/ICL020_press_button_sequence/assets/) | Present | Existing task model files present. |
| [ICL028_pack_objects_into_box](../src/tasks/ICL028_pack_objects_into_box/assets/) | Present | Existing task model files present. |
| [ICL030_classify_objects_bins](../src/tasks/ICL030_classify_objects_bins/assets/) | Present | Pen, watch, figurine, and three baskets from delivered scene records. Isaac Sim supplies the standard glass and PBR materials. |
| [ICL032_sort_blocks_size](../src/tasks/ICL032_sort_blocks_size/assets/) | Shared catalog | Five shared RoboDojo blocks matched by hash. See the runtime manifest. |
| [ICL035_fill_pen_holder](../src/tasks/ICL035_fill_pen_holder/assets/) | Present | Existing task model files present. |
| [ICL040_clean_table_and_reset](../src/tasks/ICL040_clean_table_and_reset/assets/) | Present | Task scene models and textures. The Franka code generates the flexible cloth at runtime. |
| [ICL049_align_blocks](../src/tasks/ICL049_align_blocks/assets/) | Present | Clean object models, Hard ruler and cube, and the selected Hard appearance dependencies passed live sample verification. |
| [ICL050_arrange_largest_number](../src/tasks/ICL050_arrange_largest_number/assets/) | Present | Four digit models and placement mat, including verified textures. Isaac Sim supplies the standard mat shader. |
| [ICL053_put_object_cabinet](../src/tasks/ICL053_put_object_cabinet/assets/) | Present | Cabinet root, geometry, collision and sensor layers, and original cabinet texture. Isaac Sim supplies the standard PBR shader. The selected delivered collector passed Clean000 and Hard000 with CPU physics, GPU rendering and motion planning. |
| [ICL057_play_Xylophone](../src/tasks/ICL057_play_Xylophone/assets/) | Present | Existing task model files present. |
| [ICL059_push_T](../src/tasks/ICL059_push_T/assets/) | Present | Existing task model files present. |
| [ICL060_put_bottles_into_dustbin](../src/tasks/ICL060_put_bottles_into_dustbin/assets/) | Present | Existing task model files present. |
| [ICL061_solve_equation](../src/tasks/ICL061_solve_equation/assets/) | Shared catalog | Shared Clean object models by catalog ID. Both splits use the shared Franka camera stand. The Franka code generates the paper support. |
| [ICL062_stack_bowls](../src/tasks/ICL062_stack_bowls/assets/) | Present | Existing task model files present. |

## Delivered dependency bundles

ICL012, ICL014, ICL030 and ICL053 restore two SHA256-pinned archives on first
use. Their paths are recorded in each selected native collector's
configs/delivered_source.json. The default locations are under
/nas/ouziyi/datasets/sim_franka/<task>/task_reproduction.tar.gz and
/nas/ouziyi/datasets/sim_franka/<task>/shared_assets.tar.gz.

The archive cache is isolated under XICLBENCH_CACHE_ROOT. A prepared relocated
delivery can be supplied through XICLBENCH_DELIVERY_BUNDLE_ROOT, using
<root>/<task>/reference as the restored project. The bundled task code,
configuration and Git LFS assets are accompanied by this explicit runtime
dependency. A machine running these four collectors needs access to the
recorded archives or a prepared delivery root.

The shared robot assets, simulator and motion-planning libraries use the
installation roots documented in the Franka integration guide.
