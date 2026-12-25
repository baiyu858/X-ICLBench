"""Quantify visible initial-layout coverage without changing task acceptance."""
import math

VERSION='clean_v4_reachable_inventory'
TARGETS=['cat0_0','cat0_1','cat0_2','cat1_0','cat1_1','cat2_0','cat2_1']

def evaluate(manifests, minimum_episodes=75):
    errors=[];coverage={}
    for label in TARGETS+['basket0','basket1','basket2']:
        rows=[next(o for o in m['objects'] if o['label']==label) for m in manifests]
        spans=[max(o['position_m'][i] for o in rows)-min(o['position_m'][i] for o in rows) for i in range(2)] if rows else [0,0]
        yaws=[2*math.atan2(o['quaternion_wxyz'][3],o['quaternion_wxyz'][0]) for o in rows]
        coverage[label]={'x_span_m':spans[0],'y_span_m':spans[1],
                         'yaw_span_rad':max(yaws)-min(yaws) if yaws else 0}
        if label in TARGETS and (spans[0]<.40 or spans[1]<.08):errors.append(label+': insufficient work-zone coverage')
        if label.startswith('basket') and spans[1]<.04:errors.append(label+': insufficient bin depth variation')
    assignments={tuple(m.get('zone_assignment',[])) for m in manifests}
    bin_arrangements={tuple(m.get('bin_slot_assignment',[])) for m in manifests}
    if len(bin_arrangements)<6:errors.append('Container-position coverage must include all six arrangements')
    if len(assignments)<20:errors.append('Fewer than 20 distinct object-to-zone assignments')
    if len(manifests)<minimum_episodes:errors.append('Insufficient episodes')
    if any(m.get('layout_version')!=VERSION for m in manifests):errors.append('Mixed layout versions')
    histograms={}
    for category in ('doll','pen','watch'):
        values=[m.get('initial_sorted_counts',{}).get(category) for m in manifests]
        histograms[category]={str(v):values.count(v) for v in sorted(set(values),key=str)}
        expected=set(range(3 if category=='doll' else 2))
        if set(values)!=expected:errors.append(category+': initial bin inventory coverage must equal '+str(sorted(expected)))
    return {'initial_sorted_count_histograms':histograms,'passed':not errors,'errors':errors,'episodes':len(manifests),
            'distinct_container_arrangements':len(bin_arrangements),'distinct_zone_assignments':len(assignments),'object_coverage':coverage,
            'criteria':{'target_x_span_m':.40,'target_y_span_m':.08,
                        'bin_y_span_m':.04,'distinct_zone_assignments':20}}
