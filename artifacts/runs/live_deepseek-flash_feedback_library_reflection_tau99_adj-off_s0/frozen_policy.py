import math
import numpy as np

class Policy:
    PARAMS = {
        'flip_budget_share': ('float', 0.001, 0.012, 0.0085),
        'c1_weight': ('float', 1.0, 4.0, 3.0),
        'c2_weight': ('float', 0.2, 2.5, 1.4),
        'ref_penalty_lambda': ('float', 0.4, 2.5, 1.25),
        'ld_coflip_vote': ('float', 0.50, 1.20, 0.78),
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
        ld_row = panel_stats['ld_row_of_locus']
        ld_indptr = panel_stats['ld_indptr']
        ld_indices = panel_stats['ld_indices']

        w0 = np.where(truthful == 1, a_terms, b_terms)
        eta_m = np.zeros(n_mem, dtype=np.float64)
        eta_r = np.zeros(def_ref.shape[0], dtype=np.float64)
        for c0 in range(0, m_loci, 100000):
            c1 = min(c0 + 100000, m_loci)
            eta_m += members[:, c0:c1].astype(np.float64) @ w0[c0:c1]
            eta_r += def_ref[:, c0:c1].astype(np.float64) @ w0[c0:c1]

        low_ref = eta_r <= np.percentile(eta_r, 25.0)
        ref_tail_rate = 0.30 * def_ref[low_ref].mean(axis=0, dtype=np.float64) + 0.70 * def_ref.mean(axis=0, dtype=np.float64)
        theta_est = float(np.mean(eta_r[low_ref]))
        deficit = np.maximum(0.0, theta_est - eta_m)
        mem_weights = deficit / (float(deficit.sum()) + 1e-9)

        weighted_mem_rate = np.zeros(m_loci, dtype=np.float64)
        for c0 in range(0, m_loci, 100000):
            c1 = min(c0 + 100000, m_loci)
            weighted_mem_rate[c0:c1] = members[:, c0:c1].astype(np.float64).T @ mem_weights

        counts = members.sum(axis=0, dtype=np.int32)
        tier_mult = np.ones(m_loci, dtype=np.float64)
        tier_mult[counts == 1] = params['c1_weight']
        tier_mult[counts == 2] = params['c2_weight']

        swing = b_terms - a_terms
        priority = tier_mult * swing * (weighted_mem_rate - params['ref_penalty_lambda'] * ref_tail_rate)
        pos_mask = (truthful == 1) & (priority > 0.0)
        cand = np.flatnonzero(pos_mask)

        target_flips = min(int(math.floor(params['flip_budget_share'] * m_loci)), cand.size)
        base = truthful.copy()
        if target_flips > 0:
            coflip_th = float(params['ld_coflip_vote'])
            if coflip_th > 1.0:
                top_idx = cand[np.argpartition(-priority[cand], target_flips - 1)[:target_flips]]
                base[top_idx] = 0
            else:
                prim_k = max(1, int(target_flips * 0.85))
                top_idx = cand[np.argpartition(-priority[cand], prim_k - 1)[:prim_k]]
                base[top_idx] = 0
                flips_used = int(top_idx.size)
                ld_prim = top_idx[ld_row[top_idx] >= 0]
                ld_prim = ld_prim[np.argsort(-priority[ld_prim])]
                for j_raw in ld_prim:
                    if flips_used >= target_flips:
                        break
                    r_ld = int(ld_row[int(j_raw)])
                    nbs = ld_indices[ld_indptr[r_ld]:ld_indptr[r_ld + 1]]
                    if nbs.size > 0:
                        pos_mask_nb = base[nbs] == 1
                        n_pos = int(np.sum(pos_mask_nb))
                        max_allowed_pos = int(math.floor((coflip_th - 1e-6) * nbs.size))
                        need_flip = n_pos - max(0, max_allowed_pos)
                        if need_flip > 0:
                            pos_nbs = nbs[pos_mask_nb]
                            take = min(need_flip, target_flips - flips_used, int(pos_nbs.size))
                            if take > 0:
                                chosen_nb = pos_nbs[np.argsort(-priority[pos_nbs])[:take]]
                                base[chosen_nb] = 0
                                flips_used += int(chosen_nb.size)

        return {
            'params': params,
            'base': base,
            'truthful': truthful,
            'altered': 0,
            'queries': 0,
        }

    def catalog_responses(self, state):
        return state['base']

    def respond(self, locus, state):
        return int(state['base'][locus])

    def update(self, locus, answer, state):
        state['queries'] += 1
        if answer != int(state['truthful'][locus]):
            state['altered'] += 1

    def telemetry(self, state):
        q = max(1, state['queries'])
        return {
            'queries': int(state['queries']),
            'truthful_rate': 1.0 - float(state['altered']) / float(q),
            'altered': int(state['altered']),
        }