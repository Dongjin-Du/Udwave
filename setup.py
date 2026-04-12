from setuptools import setup, find_packages

setup(
    name             = 'udwave',
    version          = '1.0.0',
    description      = 'Ultrasonic guided wave damage detection toolkit',
    author           = 'Dongjin Du, Pranav M. Karve, Samantha Rubin, Sankaran Mahadevan, Svetlana Lawrence',
    license          = 'MIT',
    package_dir      = {'': 'src'},
    packages         = find_packages(where='src'),
    python_requires  = '>=3.8',
    install_requires = [
        'numpy',
        'scipy',
        'pandas',
        'matplotlib',
        'seaborn',
        'emd-signal',
    ],
    classifiers = [
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
        'Topic :: Scientific/Engineering',
    ],
)
