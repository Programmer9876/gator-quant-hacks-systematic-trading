// cmd_walkforward.cpp -- see cmd_walkforward.hpp for the plain-words explanation.
#include "cmd_walkforward.hpp"

#include <fstream>
#include <iostream>

#include "cli_utils.hpp"
#include "config.hpp"
#include "csv_io.hpp"
#include "walkforward.hpp"

int cmd_walkforward(const std::map<std::string, std::string>& flags) {
    // A misspelled flag (say --coef instead of --coefs) must be an error, not silently ignored.
    reject_unknown_flags(flags, {"data", "config", "out", "coefs"}, "walkforward");
    std::string data_path = require_flag(flags, "data");
    std::string config_path = require_flag(flags, "config");
    std::string out_path = require_flag(flags, "out");
    std::string coefs_path = optional_flag(flags, "coefs", "");

    Dataset ds = read_dataset_csv(data_path);
    Config cfg = parse_config_file(config_path);

    std::vector<PredRow> preds;
    std::vector<CoefRow> coefs;
    run_walkforward(ds, cfg, preds, coefs);

    // Every output file is written through open_output_file() / finish_output_file(): a write
    // that fails part-way (disk full, drive gone, ...) must end in "Error: ..." and exit code 1,
    // never in a silently truncated file and exit code 0 (notes/ML_SPEC.md section 11).

    // --- preds.csv ---
    {
        std::ofstream out = open_output_file(out_path);
        out << "row_id,decision_ts,n_train,pred,prob,lambda_used,n_features_used,status\n";
        for (size_t i = 0; i < ds.row_id.size(); ++i) {
            out << ds.row_id[i] << ',' << ds.decision_ts[i] << ',' << preds[i].n_train << ','
                << fmt17g(preds[i].pred) << ',' << fmt17g(preds[i].prob) << ','
                << fmt17g(preds[i].lambda_used) << ',' << preds[i].n_features_used << ','
                << preds[i].status << '\n';
        }
        finish_output_file(out, out_path);
    }

    // --- coefs.csv (only meaningful for the three linear models) ---
    if (!coefs_path.empty()) {
        if (cfg.model == "gbm") {
            std::cerr << "Note: --coefs was given but model=gbm has no linear coefficients; "
                         "skipping coefs output.\n";
        } else {
            std::ofstream out = open_output_file(coefs_path);
            out << "row_id,b0";
            for (const std::string& name : ds.feature_names) out << ',' << name;
            out << '\n';
            for (size_t i = 0; i < ds.row_id.size(); ++i) {
                out << ds.row_id[i] << ',' << fmt17g(coefs[i].b0);
                for (double c : coefs[i].coef) out << ',' << fmt17g(c);
                out << '\n';
            }
            finish_output_file(out, coefs_path);
        }
    }

    return 0;
}
