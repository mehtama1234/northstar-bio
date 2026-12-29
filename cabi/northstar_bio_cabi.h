#ifndef NORTHSTAR_BIO_CABI_H
#define NORTHSTAR_BIO_CABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_bio_fba_wt_result {
    double wildtype_growth;
    double duality_gap;
    double max_mass_residual;
    int32_t num_metabolites;
    int32_t num_reactions;
    int32_t oracle_pass;
} ns_bio_fba_wt_result_t;

typedef struct ns_bio_fba_ko_result {
    double wildtype_growth;
    double elapsed_ms;
    int32_t total_reactions;
    int32_t essential_count;
    int32_t non_essential_count;
    int32_t oracle_pass_count;
    int32_t all_oracle_pass;
} ns_bio_fba_ko_result_t;

typedef struct ns_bio_pkpd_result {
    double optimal_dose_mg;
    double optimal_interval_h;
    double nominal_c_max;
    double nominal_trough_c_min;
    double nominal_titw;
    double population_mean_titw;
    double rk4_measured_order;
    int32_t population_size;
    int32_t toxicity_violations;
    int32_t oracle_pass;
    int32_t rk4_pass;
} ns_bio_pkpd_result_t;

typedef struct ns_bio_fold_result {
    double initial_energy;
    double final_energy;
    double initial_rg;
    double final_rg;
    double max_force_err;
    double max_fd_err;
    double elapsed_ms;
    int32_t chain_length;
    int32_t oracle_pass;
} ns_bio_fold_result_t;

const char* ns_bio_version(void);
int32_t ns_bio_abi_version(void);

int32_t ns_bio_fba_wildtype(ns_bio_fba_wt_result_t* out);
int32_t ns_bio_fba_knockout_screen(double essential_threshold, ns_bio_fba_ko_result_t* out);
int32_t ns_bio_pkpd_optimize(int32_t n_patients, ns_bio_pkpd_result_t* out);
int32_t ns_bio_fold_protein_32(int32_t n_starts, ns_bio_fold_result_t* out);

#ifdef __cplusplus
}
#endif

#endif /* NORTHSTAR_BIO_CABI_H */
