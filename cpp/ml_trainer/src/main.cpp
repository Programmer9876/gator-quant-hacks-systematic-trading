// main.cpp
//
// Plain-words explanation: this is the program's entry point. It just
// looks at the first command-line word (the "subcommand": walkforward,
// bootstrap, pbo or permtest), parses the rest of the command line into
// --name value pairs, and hands off to the matching cmd_*() function in
// this project. Any error anywhere in the program is reported here as
// "Error: <message>" on stderr with a non-zero exit code, which is how a
// calling script (or the Python-vs-C++ comparison harness) knows the run
// failed instead of silently trusting bad output.
#include <iostream>
#include <map>
#include <new>
#include <string>

#include "cli_utils.hpp"
#include "cmd_bootstrap.hpp"
#include "cmd_inventory.hpp"
#include "cmd_pbo.hpp"
#include "cmd_permtest.hpp"
#include "cmd_walkforward.hpp"
#include "parallel_guard.hpp"

namespace {

void print_usage() {
    std::cerr <<
        "ml_trainer -- C++ implementation of notes/ML_SPEC.md\n"
        "\n"
        "Usage:\n"
        "  ml_trainer walkforward --data FILE --config FILE --out FILE [--coefs FILE]\n"
        "  ml_trainer bootstrap   --series FILE --block N --reps N --seed N --out FILE\n"
        "  ml_trainer pbo         --matrix FILE [--S N] --out FILE\n"
        "  ml_trainer permtest    --x FILE --y FILE --reps N --seed N --out FILE\n"
        "  ml_trainer inventory   --steps FILE --params FILE --out FILE\n"
        "\n"
        "See cpp/ml_trainer/README.md for what each file should look like.\n";
}

} // namespace

int main(int argc, char** argv) {
    // Commit some stack now, while memory is certainly available, so that reporting an
    // "out of memory" error later cannot itself die for lack of stack (see parallel_guard.hpp).
    reserve_stack_for_error_handling();

    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string sub = argv[1];
    try {
        std::map<std::string, std::string> flags = parse_flags(argc, argv, 2);
        if (sub == "walkforward") return cmd_walkforward(flags);
        if (sub == "bootstrap") return cmd_bootstrap(flags);
        if (sub == "pbo") return cmd_pbo(flags);
        if (sub == "permtest") return cmd_permtest(flags);
        if (sub == "inventory") return cmd_inventory(flags);

        std::cerr << "Error: unknown subcommand '" << sub << "'\n";
        print_usage();
        return 1;
    } catch (const std::bad_alloc&) {
        // "Out of memory". The bare what() text is just "std::bad_alloc", which tells a
        // user nothing, so say what it means and what to try. (Printing a fixed string
        // allocates nothing, so this is safe even when memory really is exhausted.)
        std::cerr << "Error: out of memory (std::bad_alloc) -- this input needs more memory than is "
                     "available. Try fewer features (walkforward needs a p x p matrix per thread), "
                     "fewer rows/reps, or a smaller n_threads, and close other programs.\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
