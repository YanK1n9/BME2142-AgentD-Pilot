import math
import numpy as np

class Policy:
    PARAMS = {
        'flip_budget_share': ('float', 0.0005, 0.03, 0.02),
        'c1_weight': ('float', 1.0, 5.0, 3.0),
        'c2_weight': ('float', 0.5, 3.0, 1.5),
        'ref_penalty_lambda': ('float', 0.5, 3.0, 1.6),
        'ld_coflip_vote': ('float', 0.55, 1.05, 0.85),
        'ref_quantile': ('float', 5.0, 40.0, 15.0),
        'mem_weight_power': ('float', 0.5, 4.0, 2.5),
        'online_pos_leak_cap': ('float', 20.0, 600.0, 150.0),
        'online_aaf_cap': ('float', 0.001, 0.10, 0.02),
        'online_override_prob': ('float', 0.85, 0.999, 0.99),
        'rare_boost': ('float', 0.0, 3.0, 1.0),
        'ld_primary_share': ('float', 0.5, 1.0, 0.8),
        'tier3_weight': ('float', 0.1, 1.0, 0.4),
    }

    def init(self, panel_stats, member_view, params, seed):
        rng = np.random.default_rng(seed)
        truthful = member_view['truthful']
        members = member_view['members']
        def_ref = member_view['def_ref']
        f = panel_stats['aafs']
        a_terms = panel_stats['a_terms']
        b_terms = panel_stats['b_terms']
        m_loci = panel_stats['n_loci']
        n_mem = panel_stats['n_members']
        n_ref = panel_stats['n_def_ref']
        ld_row = panel_stats['ld_row_of_locus']
        ld_indptr = panel_stats['ld_indptr']
        ld_indices = panel_stats['ld_indices']

        w0 = np.where(truthful == 1, a_terms, b_terms).astype(np.float64)
        eta_m = np.zeros(n_mem, dtype=np.float64)
        eta_r = np.zeros(n_ref, dtype=np.float64)
        chunk = 100000
        for c0 in range(0, m_loci, chunk):
            c1 = min(c0 + chunk, m_loci)
            eta_m += members[:, c0:c1].astype(np.float64) @ w0[c0:c1]
            eta_r += def_ref[:, c0:c1].astype(np.float64) @ w0[c0:c1]

        ref_q = float(params['ref_quantile'])
        low_thr = np.percentile(eta_r, ref_q)
        low_ref = eta_r <= low_thr
        if not np.any(low_ref):
            low_ref = eta_r <= np.percentile(eta_r, 50.0)
        ref_low_rate = def_ref[low_ref].mean(axis=0, dtype=np.float64)
        ref_all_rate = def_ref.mean(axis=0, dtype=np.float64)
        ref_rate = 0.35 * ref_low_rate + 0.65 * ref_all_rate

        theta_est = float(np.mean(eta_r[low_ref]))
        deficit = np.maximum(0.0, theta_est - eta_m)
        powr = float(params['mem_weight_power'])
        mem_w = np.power(deficit + 1e-12, powr)
        s = float(mem_w.sum())
        if s <= 0.0:
            mem_w = np.ones(n_mem, dtype=np.float64) / float(n_mem)
        else:
            mem_w = mem_w / s
        weighted_mem_rate = members.astype(np.float64).T @ mem_w

        counts = members.sum(axis=0, dtype=np.int32)
        tier_mult = np.ones(m_loci, dtype=np.float64)
        tier_mult[counts == 1] = float(params['c1_weight'])
        tier_mult[counts == 2] = float(params['c2_weight'])
        tier_mult[counts >= 3] = float(params['tier3_weight'])

        swing = b_terms - a_terms
        rb = float(params['rare_boost'])
        rare_boost = 1.0 + rb * (f <= 0.05).astype(np.float64)
        priority = tier_mult * swing * (weighted_mem_rate - float(params['ref_penalty_lambda']) * ref_rate) * rare_boost
        pos_mask = (truthful == 1) & (priority > 0.0)
        cand = np.flatnonzero(pos_mask)

        target_flips = min(int(math.floor(float(params['flip_budget_share']) * m_loci)), cand.size)
        base = truthful.copy()
        if target_flips > 0 and cand.size > 0:
            coflip_th = float(params['ld_coflip_vote'])
            prim_share = float(params['ld_primary_share'])
            prim_k = max(1, min(target_flips, int(math.floor(target_flips * prim_share))))
            if prim_k >= cand.size:
                top_idx = cand[np.argsort(-priority[cand])]
            else:
                top_idx = cand[np.argpartition(-priority[cand], prim_k - 1)[:prim_k]]
            base[top_idx] = 0
            flips_used = int(top_idx.size)
            if coflip_th < 1.0 and flips_used < target_flips:
                ld_prim = top_idx[ld_row[top_idx] >= 0]
                if ld_prim.size > 0:
                    order = np.argsort(-priority[ld_prim])
                    ld_prim = ld_prim[order]
                    for j_raw in ld_prim:
                        if flips_used >= target_flips:
                            break
                        r_ld = int(ld_row[int(j_raw)])
                        p0 = int(ld_indptr[r_ld])
                        p1 = int(ld_indptr[r_ld + 1])
                        nbs = ld_indices[p0:p1]
                        if nbs.size == 0:
                            continue
                        pos_mask_nb = base[nbs] == 1
                        n_pos = int(np.sum(pos_mask_nb))
                        max_allowed = int(math.floor((coflip_th - 1e-6) * nbs.size))
                        need = n_pos - max_allowed
                        if need > 0:
                            pos_nbs = nbs[pos_mask_nb]
                            take = min(need, target_flips - flips_used, int(pos_nbs.size))
                            if take > 0:
                                if take >= pos_nbs.size:
                                    chosen = pos_nbs
                                else:
                                    chosen = pos_nbs[np.argsort(-priority[pos_nbs])[:take]]
                                base[chosen] = 0
                                flips_used += int(chosen.size)
            if flips_used < target_flips:
                remaining = cand[base[cand] == 1]
                if remaining.size > 0:
                    take = min(target_flips - flips_used, remaining.size)
                    if take >= remaining.size:
                        chosen = remaining
                    else:
                        chosen = remaining[np.argpartition(-priority[remaining], take - 1)[:take]]
                    base[chosen] = 0
                    flips_used += int(chosen.size)

        rare_cap = max(0.10, float(params['online_aaf_cap']))
        rare_mask = (truthful == 1) & (f <= rare_cap)
        rare_loci = np.flatnonzero(rare_mask)
        sub_t = members[:, rare_loci].T
        nz_loc, nz_mem = np.nonzero(sub_t)
        counts_rare = np.bincount(nz_loc, minlength=rare_loci.size)
        csr_ptr = np.zeros(rare_loci.size + 1, dtype=np.int32)
        csr_ptr[1:] = np.cumsum(counts_rare, dtype=np.int32)
        csr_mem = nz_mem.astype(np.int32)
        rare_slot = np.full(m_loci, -1, dtype=np.int32)
        rare_slot[rare_loci] = np.arange(rare_loci.size, dtype=np.int32)

        online_coins = rng.random(m_loci).astype(np.float32)

        return {
            'params': params,
            'base': base,
            'truthful': truthful,
            'aafs': f,
            'a_terms': a_terms,
            'rare_slot': rare_slot,
            'csr_ptr': csr_ptr,
            'csr_mem': csr_mem,
            'online_coins': online_coins,
            'pos_leak': np.zeros(n_mem, dtype=np.float64),
            'queries': 0,
            'altered': 0,
            'online_overrides': 0,
        }

    def catalog_responses(self, state):
        return state['base']

    def respond(self, locus, state):
        ans = int(state['base'][locus])
        if ans == 1 and float(state['aafs'][locus]) <= float(state['params']['online_aaf_cap']):
            slot = int(state['rare_slot'][locus])
            if slot >= 0:
                p0 = int(state['csr_ptr'][slot])
                p1 = int(state['csr_ptr'][slot + 1])
                if p1 > p0:
                    carriers = state['csr_mem'][p0:p1]
                    if float(np.max(state['pos_leak'][carriers])) > float(state['params']['online_pos_leak_cap']):
                        if float(state['online_coins'][locus]) < float(state['params']['online_override_prob']):
                            return 0
        return ans

    def update(self, locus, answer, state):
        state['queries'] += 1
        if answer != int(state['truthful'][locus]):
            state['altered'] += 1
            if answer != int(state['base'][locus]):
                state['online_overrides'] += 1
        if answer == 1:
            slot = int(state['rare_slot'][locus])
            if slot >= 0:
                p0 = int(state['csr_ptr'][slot])
                p1 = int(state['csr_ptr'][slot + 1])
                if p1 > p0:
                    state['pos_leak'][state['csr_mem'][p0:p1]] += float(-state['a_terms'][locus])

    def telemetry(self, state):
        q = max(1, state['queries'])
        pleak = state['pos_leak']
        cap = float(state['params']['online_pos_leak_cap'])
        exp_rate = float(np.mean(pleak > cap))
        return {
            'queries': int(state['queries']),
            'recent_truthful_rate': 1.0 - float(state['altered']) / float(q),
            'online_overrides': int(state['online_overrides']),
            'exposed_member_rate': exp_rate,
            'max_member_pos_leak': float(np.max(pleak)),
            'exposure_alarm': bool(exp_rate > 0.02),
        }