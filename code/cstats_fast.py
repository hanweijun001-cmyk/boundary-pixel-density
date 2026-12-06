"""Run cstats with the faster cached AP implementation."""

import fast_ap

# Windows spawn executes this top level as __mp_main__ in each worker.
fast_ap.install()

import cstats


if __name__ == '__main__':
    cstats.main()
