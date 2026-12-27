#!/usr/bin/env python3
# encoding: utf-8

"""
A standalone script to print the path of the database folder in RMG's settings.
"""

from rmgpy import settings as rmg_settings


def main():
    """Print the path, and nothing else."""
    print(rmg_settings['database.directory'])


if __name__ == '__main__':
    main()
