"""Optional upstream TouchLab Fixed 2.5 -> Flow Ball adapter.

In an isolated runner call install(flow, fixed), enable scene['flow_fixed_hand'],
then uninstall(flow) when finished. Both arguments are imported plugin modules.
For direct integration only weight, begin and propose are needed. No extra
handlers, operators, timers, keyframes or Fixed rig are created.
"""
from functools import wraps
from types import SimpleNamespace
import math
import numpy as np

_TAG = '_touchlab_fixed_provider_v25'


def weight(scene):
    """Scene-scoped and disabled by default. Ignore unrelated receiver types."""
    if not scene.get('flow_fixed_hand') or scene.get('flow_external'):
        return 0.
    x = float(scene.get('flow_fixed_weight', .8))
    return min(1., max(0., x)) if math.isfinite(x) else 0.


def begin(field, scene):
    field.fixed_weight = weight(scene)
    field.grip_effort = 0.
    field.fixed_calls = 0
    field.fixed_delta_deg = [0.] * 5


def _geometry(fixed, field, k):
    # Both rigs represent index through thumb in mm, using the same local
    # flexion basis. Always use the current compressed pad, never a rest copy.
    part = field.parts[k]
    cache = getattr(field, '_fixed_view', None)
    if cache is None:
        cache = field._fixed_view = {}
    view = cache.get(k)
    if view is None or view.parts[k] is not part:
        axial = part[3].sum(1) + part[6][:, 1]
        moving = np.flatnonzero(axial > 12.)[::4]
        tip = np.flatnonzero(axial > part[2][0] - 5.)[::3]
        if not len(moving) or not len(tip):
            raise ValueError('Incompatible Flow finger geometry')
        view = SimpleNamespace(parts={k: part}, coarse={k: field.small[k]},
                 axial={k: axial}, mobile={k: fixed.subset(part, moving)},
                 distal={k: fixed.subset(part, tip)})
        cache[k] = view
    return view


def propose(fixed, field, k, origin, basis, free, yaw):
    """Return the pre-contact target only. Flow remains the sole rig writer."""
    mix = getattr(field, 'fixed_weight', 0.)
    if not mix or fixed is None or field.soft is None or field.vessel or field.hand_up:
        return free
    # Fade out as the wrist rolls. Never transfer the upright arch solution
    # onto an inverted hand or interfere with the palm basin and its cup.
    mix *= fixed.smooth((float(basis[2, 2]) - .25) / .45)
    if not mix:
        return free
    # Outside the crown, the final Flow fit handles the usual free motion.
    gap = .235 - 1.48 * field.squeeze[k]
    q = fixed.finger_xyz(field.small[k], origin, basis, -free, yaw)
    margin = float(np.min(q[:,2] - field.hand_floor(*q[:,:2].T))) - gap
    field.fixed_delta_deg[k] = 0.
    if margin > 2.:
        return free
    view = _geometry(fixed, field, k)
    target, _, _ = fixed.arch_fit(view, k, free, yaw, origin, basis,
                                   field.hand_floor, gap)
    field.fixed_calls += 1
    # Bound the upstream correction without eliminating the distal drape.
    # Flow still tests the full digit against both the soft ball and wet layer.
    correction = (target - free) * mix
    peak = float(np.max(np.abs(correction)))
    if not math.isfinite(peak):
        raise ValueError('Non-finite Fixed joint proposal')
    cap = math.radians(20.)
    if peak > cap:
        correction *= cap / peak
    field.fixed_delta_deg[k] = math.degrees(min(peak, cap))
    return free + correction


def install(flow, fixed):
    """Reversible adapter for the unmodified QA versions of the two add-ons."""
    if tuple(fixed.DIGITS) != tuple(flow.NAMES) or fixed.bl_info['version'][:2] != (2, 5):
        raise ValueError('Requires TouchLab Fixed 2.5 and compatible Flow fingers')
    prior = getattr(flow, _TAG, None)
    if prior is not None:
        if prior.fixed is fixed:
            return
        raise RuntimeError('Uninstall the previous Fixed provider first')
    originals = (flow.Field.update, flow.Field.fit, flow.signature)
    update, fit, signature = originals

    @wraps(update)
    def update_field(self, s, dt, draw=True):
        begin(self, s)
        return update(self, s, dt, draw)

    @wraps(fit)
    def fit_digit(self, k, origin, basis, free, yaw, force, mu):
        free = propose(fixed, self, k, origin, basis, free, yaw)
        prior=fit(self,k,origin,basis,free,yaw,force,mu)
        if getattr(self,'grip_effort',0.)>0. and getattr(self.soft,'dome_enabled',False):
            from . import grasp
            return grasp.close(flow,self,k,origin,basis,free,yaw,prior)
        return prior

    @wraps(signature)
    def stamp(s, o):
        sig = signature(s, o)
        strength = weight(s)
        return sig + (strength,) if strength else sig

    hooks = (update_field, fit_digit, stamp)
    setattr(flow, _TAG, SimpleNamespace(fixed=fixed, original=originals, hooks=hooks))
    flow.Field.update, flow.Field.fit, flow.signature = hooks


def uninstall(flow):
    provider = getattr(flow, _TAG, None)
    if provider is None:
        return
    if (flow.Field.update, flow.Field.fit, flow.signature) != provider.hooks:
        raise RuntimeError('Another provider has since changed the Flow hooks')
    flow.Field.update, flow.Field.fit, flow.signature = provider.original
    delattr(flow, _TAG)