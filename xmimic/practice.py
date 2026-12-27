"""Which clips to practise: more of those that make the policy fall.

Nearly all of BONES-SEED is solved within a minute; the remaining falls sit in a few small families of motions (flips, crawling)
and in single clips of large ones (jogging backwards). The run counts for every clip its falls and the distance it was tracked,
in whole clips. Their ratio is a fall rate, shrunk towards the rate of the clip's family, and that one towards the rate of the
library, so clips that were hardly seen are judged by their relatives. A share of the resets goes to clips in proportion to
P(fall)^b, all others are uniform. At first all clips fall alike and the rule equals the uniform one, so it needs no schedule.

A pass of the world-model screen counts as one more run through every clip and is booked into the same numbers.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .moment_kinds import FALLS, LOW, ON_FLOOR
from .postures import POSTURES
from .put import put, scalar


def twins(names):
    """For every clip the index that holds its evidence: a mirrored clip ``X_M`` shares that of ``X`` (the policy is mirror tied)."""
    index = {n: i for i, n in enumerate(names)}
    return np.asarray([index.get(n[:-2], i) if n.endswith("_M") else i for i, n in enumerate(names)], np.int32)


def ascent_clips(height, ends):
    """One draw per upward crossing, ignoring clip boundaries and the last half second."""
    above = np.asarray(height) >= 0.45
    frames = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    ends = np.asarray(ends)
    clips = np.searchsorted(ends, frames)
    starts = np.concatenate(([0], ends[:-1] + 1))
    valid = (frames > starts[clips]) & (frames + 25 <= ends[clips])
    if not valid.any():
        raise ValueError("No motion rises above 45 cm with at least 25 steps remaining")
    return clips[valid].astype(np.int32)


def low_end_clips(height, starts, ends, tail: int = 32, z_max: float = 0.45):
    """Clips whose last ``tail`` frames (inclusive of ``ends``) all stay below ``z_max`` m."""
    h = np.asarray(height)
    starts, ends = np.asarray(starts, np.int32), np.asarray(ends, np.int32)
    idx = np.maximum(ends[:, None] - np.arange(tail, dtype=np.int32), starts[:, None])
    ok = (ends >= starts) & (h[idx] < z_max).all(axis=1)
    clips = np.flatnonzero(ok).astype(np.int32)
    if len(clips) == 0:
        raise ValueError("No motion ends with sustained low pelvis height")
    return clips


PHASES, NEVER = 4, np.iinfo(np.int32).max  # room for the changes of --practice_next
MOMENTS = 2**17  # room for the stretches of the library at which policies fall most (--practice_moments), and for the visits to rare postures (--practice_postures)
MOMENT_LEAD = (75, 145)  # so many control steps before such a moment a start lies: where the falls have their cause
FIRST = 512  # room for the clips whose first pose has touching legs (--practice_first_pose)
REAL = 1024  # room for the clips that fell, or nearly fell, in the real simulator and get starts of their own (--practice_real_at)


class Practice:
    """``family``: the family of every clip. The settings live in the state, so runs that differ in them share a program."""

    def __init__(self, motion, family, share=0.4, size_power=1.0, risk_power=1.0, decay=0.9995, clip_prior=1.0, repeat=0.0, fail_lead: int = 0,
                 ascent_share: float = 0.0, margin_power: int = 0, low_end_share: float = 0.0,
                 deep_share: float = 0.0, deep=None, real: bool = False, even: bool = False, moments=None, moment_share: float = 0.0, postures=None, posture_share: float = 0.0,
                 imagined_lead: tuple[int, int] | None = None, moment_tail: int = 0, first_pose: int = 0):
        self.imagined_lead = imagined_lead or (0, MOMENT_LEAD[1])
        family = np.unique(np.asarray(family), return_inverse=True)[1].astype(np.int32)
        assert len(family) == len(motion.clip_start), "one family per clip"
        self.family, self.twin = put(family), put(twins(list(motion.names)))
        self.size = put(np.bincount(family), jnp.float32)
        self.fail_lead = int(fail_lead)
        self.margin_power = margin_power
        self.ascent_share = ascent_share
        self.low_end_share = low_end_share
        self.deep_share = deep_share
        self.even = even  # room in the state for the list of the clips that share the practice starts equally (``evenly``)
        self.moments = None if moments is None else {"moment_share": scalar(np.float32, moment_share), **self.spots("moment", moments, FALLS, motion)}  # starts before the moments at which policies fall most
        if moments is not None and moment_tail:  # the way up from the floor belongs to the moment
            self.moments["moment_tail"] = scalar(np.int32, moment_tail)
        if moments is not None:  # how many of these moments a clip has
            self.moments_in = np.bincount(moments[:, 1], minlength=len(motion.clip_start)).astype(float)
            self.last_moment = np.zeros(len(motion.clip_start), int)  # the control step at which the last one ends
            np.maximum.at(self.last_moment, moments[:, 1], moments[:, 3])
            self.moment_intervals = moments  # on the host for planning the pass
            self.moment_kinds = tuple(moments[:, :2].T)  # (kind, clip) of every moment
        if postures is not None:  # how rare the postures of a clip are: its share of the draw below
            self.rarity = np.bincount(postures[:, 1], 1 / np.bincount(postures[:, 0])[postures[:, 0]], len(motion.clip_start))
        self.postures = None if postures is None else {"posture_share": scalar(np.float32, posture_share), **self.spots("posture", postures, np.ones(POSTURES), motion)}  # starts spread evenly over the postures
        self.first_pose = first_pose  # room in the state for so many joint angles of every first pose that evaluations change (first_poses)
        self.real = real  # room in the state for the falls of a pass in the real simulator (real_pass.RealPass)
        if deep_share:  # ``deep``: True for the clips whose first frame lies deep in the floor (floor.Floor)
            self.deep = put(np.flatnonzero(deep), jnp.int32)
        if ascent_share:
            self.ascents = put(ascent_clips(motion.root_p[:, 2], motion.clip_end))
        if low_end_share:
            self.low_ends = put(low_end_clips(motion.root_p[:, 2], motion.clip_start, motion.clip_end))
        self.settings = {"share": share, "size_power": size_power, "risk_power": risk_power, "decay": decay, "clip_prior": clip_prior, "repeat": repeat}

    @staticmethod
    def phase(spec):
        """Up to PHASES changes of the sampling distribution, "iteration,share,risk,size" divided by semicolons, passed as data to the actor."""
        if not spec:
            return jnp.int32(-1), {}
        try:
            rows = [(int(when), float(share), float(risk), float(size)) for when, share, risk, size in (p.split(",") for p in spec.split(";"))]
        except ValueError as exc:
            raise ValueError("practice_next expects iteration,share,risk,size, several of them divided by semicolons") from exc
        when, share, risk, size = zip(*rows)
        if len(rows) > PHASES or list(when) != sorted(set(when)) or not 0 < when[0] <= when[-1] < NEVER or not all(0 <= v <= 1 for v in share):
            raise ValueError(f"practice_next needs at most {PHASES} growing positive iterations and shares in [0, 1]")
        if any(not np.isfinite(v) or v < 0 for v in (*risk, *size)):
            raise ValueError("practice_next needs finite nonnegative exponents")
        pad = lambda x, rest, t: jnp.asarray((*x, *[rest] * (PHASES - len(x))), t)  # noqa: E731
        return pad(when, NEVER, jnp.int32), {k: pad(v, 0.0, jnp.float32) for k, v in (("share", share), ("risk_power", risk), ("size_power", size))}

    @staticmethod
    def schedule(s, iteration, phase):
        """Change only sampling weights. Keep evidence for every clip and its mirror."""
        start, new = phase
        begun = jnp.sum(iteration >= start)  # the last of them holds
        return {**s, **{k: jnp.where(begun > 0, v[jnp.maximum(begun - 1, 0)], s[k]) for k, v in new.items()}}

    @staticmethod
    def spots(name, rows, weight, motion):
        """The part of the state that holds places of the library before which starts can lie. ``rows``: (group, clip, first step, last step), sorted by
        group (from 1); ``weight``: of every group."""
        rows = np.asarray(rows, np.int32)
        if len(rows) > MOMENTS or (np.diff(rows[:, 0]) < 0).any():
            raise ValueError(f"the list of {name}s must be sorted and have at most {MOMENTS} rows")
        group, clip, first, last = rows.T
        length = np.asarray(motion.clip_end) - np.asarray(motion.clip_start)
        if clip.min() < 0 or clip.max() >= len(length) or (first < 0).any() or (first > last).any() or (last > length[clip]).any():
            raise ValueError(f"the list of {name}s belongs to another library")
        count = np.bincount(group - 1, minlength=len(weight))
        total = np.cumsum(np.where(count > 0, weight, 0.0))
        return {f"{name}s": put(np.pad(rows[:, 1:], ((0, MOMENTS - len(rows)), (0, 0)))), f"{name}_from": put(np.append(0, np.cumsum(count)), jnp.int32),
                f"{name}_cdf": put(total / total[-1], jnp.float32)}  # fmt: skip

    @staticmethod
    def share_phases(phases):
        """((iteration, share), ...) as data for ``share_now``."""
        room = 4
        at, share = zip(*phases)
        return put(at + (np.iinfo(np.int32).max,) * (room - len(at)), jnp.int32), put((0.0, *share) + (0.0,) * (room - len(at)), jnp.float32)

    @staticmethod
    def share_now(s, iteration, name, phases):
        """The share of all starts that lie before a ``name`` (moment or posture), from this iteration on."""
        at, share = phases
        return {**s, f"{name}_share": share[(iteration >= at).sum()]}

    def inputs(self):
        """The settings of the rule, the lists of moments and postures, and room for what later passes put in. All the program of the initial state needs goes
        in as data: the options themselves are not part of the name under which that program is stored (aot_cache)."""
        return {**{k: scalar(np.float32, v) for k, v in self.settings.items()}, **(self.moments or {}), **(self.postures or {}),
                **(self.evenly(()) if self.even else {}), **(self.fell_for_real((), (), 0.0) if self.real else {}),
                **(self.first_poses((), np.zeros((0, self.first_pose)), len(self.family)) if self.first_pose else {})}  # fmt: skip

    def init(self, settings=None):
        zero = jnp.zeros(len(self.family))
        st = {"falls": zero, "distance": zero, **(settings or self.inputs())}
        if self.fail_lead > 0:
            st["fail_off"] = jnp.full(len(self.family), -1, jnp.int32)
        return st

    def evenly(self, clips):
        """The part of the state that spreads the practice starts evenly over ``clips``. Without clips the risk rule goes on."""
        listed = np.zeros(len(self.family), np.float32)
        listed[np.asarray(clips, np.int64)] = 1.0 / max(len(clips), 1)
        return {"even": put(listed), "even_on": scalar(np.bool_, len(clips) > 0)}

    @staticmethod
    def first_poses(clips, q, n):
        """The part of the state with the joint angles ``q`` from which the ``clips`` (sorted, of ``n``) start in the evaluation. The rest of the room belongs to no clip."""
        room = FIRST - len(clips)
        if room < 0:
            raise ValueError(f"--practice_first_pose: {len(clips)} first poses, there is room for {FIRST}")
        return {"first_clip": put(np.pad(np.asarray(clips, np.int32), (0, room), constant_values=n)), "first_q": put(np.pad(np.asarray(q, np.float32), ((0, room), (0, 0))))}

    @staticmethod
    def first_pose_at(s, motion, frames):
        """(which ``frames`` are first frames with such a pose, their joint angles)"""
        clip = motion.clip_id[frames]
        row = jnp.minimum(jnp.searchsorted(s["first_clip"], clip), FIRST - 1)
        return (s["first_clip"][row] == clip) & (frames == motion.clip_start[clip]), s["first_q"][row]

    @staticmethod
    def fell_for_real(clips, weight, share, fall=None, lead=(0, 0)):
        """The part of the state that gives ``share`` of all starts to ``clips``, in proportion to their ``weight`` (the REAL heaviest).
        Without clips nothing changes. ``fall``: the control step of every clip's fall, ``lead``: how many steps before it the starts lie."""
        clips, weight = np.asarray(clips, np.int32), np.asarray(weight, np.float64)
        top = np.argsort(-weight, kind="stable")[:REAL]
        top = top[weight[top] > 0]
        fall = np.zeros(len(clips), np.int32) if fall is None else np.asarray(fall, np.int32)
        cdf = np.cumsum(weight[top]) / max(weight[top].sum(), 1e-12)
        cdf[-1:] = 1.0  # against rounding
        return {"real_share": scalar(np.float32, share if len(top) else 0.0), "real_clips": put(np.pad(clips[top], (0, REAL - len(top))), jnp.int32),
                "real_fall": put(np.pad(fall[top], (0, REAL - len(top))), jnp.int32), "real_lead": put(lead, jnp.int32),
                "real_cdf": put(np.pad(cdf, (0, REAL - len(top)), constant_values=1.0), jnp.float32)}  # fmt: skip

    def risk(self, s):
        """P(fall) of every clip. ``clip_prior``: how many clips of tracking the family's rate is worth against the clip's own."""
        total = lambda x: jnp.zeros(len(self.size)).at[self.family].add(x)  # noqa: E731
        library = (s["falls"].sum() + 1) / (s["distance"].sum() + 1)
        family = ((total(s["falls"]) + library) / (total(s["distance"]) + 1))[self.family]
        own = (s["falls"][self.twin] + s["clip_prior"] * family) / (s["distance"][self.twin] + s["clip_prior"])
        return 1 - jnp.exp(-own)

    def chance(self, s):
        """Per-clip practice probability. When ``repeat > 0``, caps each clip at ``repeat / N`` (overflow returns to uniform)."""
        w = self.size[self.family] ** (s["size_power"] - 1) * self.risk(s) ** s["risk_power"]
        p = s["share"] * w / jnp.maximum(w.sum(), 1e-12)
        if self.even:
            p = jnp.where(s["even_on"], s["share"] * s["even"], p)
        return jnp.where(s["repeat"] > 0.0, jnp.minimum(p, s["repeat"] / len(w)), p)

    def sample(self, motion, s, key, n, imagined: bool = False, spread: bool = False):
        """``n`` start frames. Without fail_lead, half of the practice starts at frame 0; with fail_lead > 0, clips with a
        recorded fail_off draw 40% frame 0, 45% [lead/2 .. lead+25] frames before fail_off, and 15% uniform inside the clip.
        ``imagined``: starts of imagined rollouts. They are too short to reach a fall from its cause, so together they cover the whole way."""
        if self.fail_lead > 0:
            k_share, k_clip, k_frame, k_head, k_lead = jax.random.split(key, 5)
        else:
            k_share, k_clip, k_frame, k_head = jax.random.split(key, 4)
        cdf = jnp.cumsum(self.chance(s))
        if spread:
            practise, clip = _reference_grid(cdf, k_clip, k_share, n)
        else:
            u = jax.random.uniform(k_clip, (n,))
            practise = jax.random.uniform(k_share, (n,)) < cdf[-1]
            clip = jnp.where(practise, _pick(cdf, u), _below(u, len(cdf)))
        start = motion.clip_start[clip]
        inside = start + _below(jax.random.uniform(k_frame, (n,)), motion.clip_end[clip] - start)
        if self.fail_lead > 0:
            u_loc = jax.random.uniform(k_head, (n,))
            off = s["fail_off"][self.twin[clip]]
            lo_lead = self.fail_lead // 2
            span_lead = max(self.fail_lead + 25 - lo_lead + 1, 1)
            lead_draw = lo_lead + jax.random.randint(k_lead, (n,), 0, span_lead)
            max_off = jnp.maximum(motion.clip_end[clip] - start - 1, 0)
            lead_f = start + jnp.clip(off - lead_draw, 0, max_off)
            loc_off = jnp.where(u_loc < 0.40, start, jnp.where(u_loc < 0.85, lead_f, inside))
            loc_no_off = jnp.where(u_loc < 0.5, start, inside)
            chosen = jnp.where(practise, jnp.where(off >= 0, loc_off, loc_no_off), inside)
        else:
            chosen = jnp.where(practise & (jax.random.uniform(k_head, (n,)) < 0.5), start, inside)
        if self.ascent_share and not self.low_end_share:
            k_draw, k_start, k_blend = jax.random.split(jax.random.fold_in(key, 731), 3)
            clip = self.ascents[_below(jax.random.uniform(k_draw, (n,)), len(self.ascents))]
            start = motion.clip_start[clip]
            frame = start + _below(jax.random.uniform(k_start, (n,)), motion.clip_end[clip] - start)
            chosen = jnp.where(jax.random.uniform(k_blend, (n,)) < self.ascent_share, frame, chosen)
        elif self.low_end_share:
            k_draw, k_start, k_blend = jax.random.split(jax.random.fold_in(key, 731), 3)
            u_blend = jax.random.uniform(k_blend, (n,))
            if self.ascent_share:
                clip_a = self.ascents[_below(jax.random.uniform(k_draw, (n,)), len(self.ascents))]
                start_a = motion.clip_start[clip_a]
                frame_a = start_a + _below(jax.random.uniform(k_start, (n,)), motion.clip_end[clip_a] - start_a)
                chosen = jnp.where(u_blend < self.ascent_share, frame_a, chosen)
            k_ldraw, k_lstart = jax.random.split(jax.random.fold_in(key, 739), 2)
            clip_l = self.low_ends[_below(jax.random.uniform(k_ldraw, (n,)), len(self.low_ends))]
            start_l = motion.clip_start[clip_l]
            frame_l = start_l + _below(jax.random.uniform(k_lstart, (n,)), motion.clip_end[clip_l] - start_l)
            chosen = jnp.where((u_blend >= self.ascent_share) & (u_blend < self.ascent_share + self.low_end_share), frame_l, chosen)
        if self.deep_share:
            # Every such clip is equally likely whatever its falls, so one that is never learned cannot push the others out.
            k_use, k_which, k_head, k_frame = jax.random.split(jax.random.fold_in(key, 1511), 4)
            clip = self.deep[_below(jax.random.uniform(k_which, (n,)), len(self.deep))]
            start = motion.clip_start[clip]
            inside = start + _below(jax.random.uniform(k_frame, (n,)), motion.clip_end[clip] - start)
            frame = jnp.where(jax.random.uniform(k_head, (n,)) < 0.5, start, inside)
            chosen = jnp.where(jax.random.uniform(k_use, (n,)) < self.deep_share, frame, chosen)
        k_use, *k_moment = jax.random.split(jax.random.fold_in(key, 2909), 6)
        u_use, taken = jax.random.uniform(k_use, (n,)), 0.0  # one draw decides between moments, postures and the rest, so the shares add up
        if self.moments is not None:  # first the kind of moment by its share of the falls, then one stretch of that kind, then a step in it
            k_kind, k_which, k_late, k_step, k_lead = k_moment
            kind = _pick(s["moment_cdf"], jax.random.uniform(k_kind, (n,)))
            row = s["moment_from"][kind]
            clip, first, last = s["moments"][row + _below(jax.random.uniform(k_which, (n,)), s["moment_from"][kind + 1] - row)].T
            late = (kind == ON_FLOOR) & (jax.random.uniform(k_late, (n,)) < 0.5)  # stretches on the floor are long, and the falls come where they end
            first = jnp.where(late, jnp.maximum(first, last - 49), first)
            if "moment_tail" in s:
                last = jnp.where((kind == ON_FLOOR) | (kind == LOW), jnp.minimum(last + s["moment_tail"], motion.clip_end[clip] - motion.clip_start[clip]), last)
            step = first + _below(jax.random.uniform(k_step, (n,)), last - first + 1)
            low, high = self.imagined_lead if imagined else MOMENT_LEAD
            frame = motion.clip_start[clip] + jnp.maximum(step - low - _below(jax.random.uniform(k_lead, (n,)), high - low + 1), 0)
            taken = s["moment_share"]
            chosen = jnp.where(u_use < taken, frame, chosen)
        if self.postures is not None:  # first a posture, all equally likely, then a clip that takes it, then a step of that visit: the start lies up to MOMENT_LEAD[1] steps before it, or --practice_imagined_lead
            k_group, k_which, k_step, k_lead = jax.random.split(jax.random.fold_in(key, 3203), 4)
            group = _pick(s["posture_cdf"], jax.random.uniform(k_group, (n,)))
            row = s["posture_from"][group]
            clip, first, last = s["postures"][row + _below(jax.random.uniform(k_which, (n,)), s["posture_from"][group + 1] - row)].T
            step = first + _below(jax.random.uniform(k_step, (n,)), last - first + 1)
            low, high = self.imagined_lead if imagined else (0, MOMENT_LEAD[1])
            step = step - low if low else step
            frame = motion.clip_start[clip] + jnp.maximum(step - _below(jax.random.uniform(k_lead, (n,)), high - low + 1), 0)
            chosen = jnp.where((u_use >= taken) & (u_use < taken + s["posture_share"]), frame, chosen)
        if self.real:  # the clips that fell in the real simulator by their weights, half of their starts at frame 0
            k_use, k_which, k_head, k_frame = jax.random.split(jax.random.fold_in(key, 2153), 4)
            row, u = _pick(s["real_cdf"], jax.random.uniform(k_which, (n,))), jax.random.uniform(k_frame, (n,))
            clip = s["real_clips"][row]
            start = motion.clip_start[clip]
            inside = start + _below(u, motion.clip_end[clip] - start)
            frame = jnp.where(jax.random.uniform(k_head, (n,)) < 0.5, start, inside)
            low, high = s["real_lead"][0] * (not imagined), s["real_lead"][1]
            before = start + jnp.maximum(s["real_fall"][row] - low - _below(u, high - low + 1), 0)
            frame = jnp.where(high > 0, before, frame)
            chosen = jnp.where(jax.random.uniform(k_use, (n,)) < s["real_share"], frame, chosen)
        return chosen

    def update(self, motion, s, frame, steps, fell, done, peak=None):
        """Books the episodes that ended in this control step (``frame``: where, ``steps``: after how many)."""
        clip = motion.clip_id[jnp.minimum(frame, motion.num_frames - 1)]
        part = steps / jnp.maximum(motion.clip_end[clip] - motion.clip_start[clip], 1)
        if self.fail_lead > 0:
            n_clips = len(self.family)
            hit = jnp.asarray(done, jnp.bool_) & (jnp.asarray(fell) > 0)
            dst = jnp.where(hit, self.twin[clip], n_clips)
            off = jnp.maximum(frame - motion.clip_start[clip], 0).astype(jnp.int32)
            s = {**s, "fail_off": s["fail_off"].at[dst].set(off, mode="drop")}
        # A near miss may change sampling odds but must never overwrite a real fall location.
        if self.margin_power:
            partial = 0.5 * jnp.clip(peak, 0., 1.) ** self.margin_power
            fell = jnp.where(fell, 1., partial)
        return self.book(s, self.twin[clip], jnp.where(done, fell, 0.0), jnp.where(done, part, 0.0), s["decay"])

    def screened(self, s, score, worst_off=None):
        """Books a pass of the world-model screen. ``score``: its verdict per clip, nan for clips it did not play (screen.Screen).
        Against the simulator, 0.2 % of the clips scored 0.6-0.9 fall, 0.9 % of 0.9-1.2, 7 % of 1.2-2 and 80 % above 2: the curve below."""
        if self.fail_lead > 0 and worst_off is not None:
            n_clips = len(self.family)
            dst = jnp.where(score > 0.8, self.twin, n_clips)
            s = {**s, "fail_off": s["fail_off"].at[dst].set(jnp.asarray(worst_off, jnp.int32), mode="drop")}
        p, played = jnp.clip(jax.nn.sigmoid(4 * (score - 2.15)), 0, 0.95), ~jnp.isnan(score)
        return self.book(s, self.twin, jnp.where(played, -jnp.log1p(-p), 0.0), played.astype(jnp.float32), 1.0)

    @staticmethod
    def book(s, clip, falls, distance, decay):
        add = lambda x, v: (x * decay).at[clip].add(v)  # noqa: E731
        return {**s, "falls": add(s["falls"], falls), "distance": add(s["distance"], distance)}


def _reference_grid(cdf, shift_key, order_key, n):
    """Systematic sampling from the mixture of practice and uniform reference starts.

    Each batch covers the unit interval at spacing 1/n. A shared random offset
    and a random order keep the marginal law of each start unchanged.
    """
    rank = jax.random.permutation(order_key, n)
    u = (rank + jax.random.uniform(shift_key)) / n
    u = jnp.minimum(u, jnp.float32(1. - 2**-24))
    mass = cdf[-1]
    practice = u < mass
    chosen = jnp.searchsorted(cdf, u, side="right", method="scan_unrolled").clip(0, len(cdf) - 1)
    ordinary = (u - mass).clip(0., 1.) / jnp.maximum(1. - mass, 2**-24)
    return practice, jnp.where(practice, chosen, _below(ordinary, len(cdf)))


def _pick(cdf, u):
    """The clip whose piece of the running sum ``cdf`` holds the share ``u`` of the total. Unrolled, the search is one kernel; by
    default it is a loop on the card, with four launches in each of its 17 rounds."""
    return jnp.searchsorted(cdf, u * cdf[-1], side="right", method="scan_unrolled").clip(0, len(cdf) - 1)


def _below(u, n):
    """Uniform integers in [0, n) from uniform numbers in [0, 1)."""
    return jnp.minimum((u * n).astype(jnp.int32), jnp.maximum(n - 1, 0))
