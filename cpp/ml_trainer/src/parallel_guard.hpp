// parallel_guard.hpp
//
// Plain-words explanation: the walk-forward fits and the pbo combinations run
// inside OpenMP "parallel for" loops (many CPU threads at once). C++ has one
// hard rule for those loops: an exception (an error such as std::bad_alloc =
// "out of memory", or a failed bounds check in the debug build) is NOT allowed
// to travel OUT of the loop body. If one tries, the C++ runtime gives up on the
// spot with std::terminate(): the program dies with "terminate called after
// throwing an instance of ..." and exit code 3 (or a stack overflow), and the
// normal "Error: ..." handler in main() never runs.
//
// ParallelErrorTrap fixes that. Put the work of ONE loop iteration inside
// trap.run([&] { ... }); the trap catches anything thrown, remembers the FIRST
// error, and makes the remaining iterations skip their work. After the loop
// (outside the parallel region, where throwing is fine) call
// trap.rethrow_if_failed() and the error comes out the normal way, so the user
// sees a clean "Error: ..." and exit code 1.
//
//     ParallelErrorTrap trap;
//     #pragma omp parallel for
//     for (int i = 0; i < n; ++i) {
//         trap.run([&] { do_the_work_for(i); });
//     }
//     trap.rethrow_if_failed();
//
// Nothing in here allocates heap memory while an error is being recorded (an
// std::exception_ptr is just a counted pointer to the exception that is
// already in flight), so it also works when the error IS "out of memory".
//
// One more trap for the "out of memory" case, and why reserve_stack_for_error_handling()
// exists: Windows hands a thread its stack a few KB at a time, committing more pages only
// when the code reaches them. Throwing and catching an exception needs several KB of
// FRESH stack (the unwinder and the OS exception dispatcher run on the thread's own stack).
// If the very reason for the exception is that the process has hit its memory limit, that
// fresh stack cannot be committed either, and Windows kills the program with a stack
// overflow (exit code 0xC00000FD) instead of letting it print "Error: ...". The cure is to
// commit a generous block of stack EARLY, while memory is still available: the pages stay
// committed for the life of the thread, so unwinding later never has to ask for more.
#pragma once

#include <atomic>
#include <cstddef>
#include <exception>

// Commits ~256 KB of the CURRENT thread's stack (below the caller) by touching one byte in
// every 4 KB page; the pages stay committed after this function returns. Cheap (64 stores).
// Called at the start of main() and before every parallel-loop iteration, so each thread has
// it. `volatile` stops the compiler from deleting the "useless" writes.
inline void reserve_stack_for_error_handling() noexcept {
    volatile char block[256 * 1024];
    for (std::size_t i = 0; i < sizeof(block); i += 4096) block[i] = 0;
}

class ParallelErrorTrap {
public:
    // Runs body() unless some iteration already failed. Never throws.
    template <typename Body>
    void run(Body&& body) noexcept {
        if (failed_.load(std::memory_order_relaxed)) return; // stop doing work after the first error
        reserve_stack_for_error_handling(); // see the note at the top of this file
        try {
            body();
        } catch (...) {
            // Only one thread at a time may write first_error_, and only the first
            // error is kept (later ones are usually the same problem repeating).
#pragma omp critical(ml_trainer_parallel_error_trap)
            {
                if (!first_error_) first_error_ = std::current_exception();
            }
            failed_.store(true, std::memory_order_relaxed);
        }
    }

    // Call AFTER the parallel loop has finished: re-throws the first recorded error, if any.
    void rethrow_if_failed() const {
        if (first_error_) std::rethrow_exception(first_error_);
    }

private:
    std::atomic<bool> failed_{false};
    std::exception_ptr first_error_;
};
