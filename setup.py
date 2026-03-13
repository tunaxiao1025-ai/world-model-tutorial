from setuptools import setup, find_packages

setup(
    name='world-model-tutorial',
    version='0.1.0',
    description='Hands-on World Model learning tutorial',
    author='tunaxiao',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    python_requires='>=3.8',
    install_requires=[
        'torch>=2.0.0',
        'numpy>=1.24.0',
    ],
    extras_require={
        'dev': [
            'jupyter>=1.0.0',
            'ipython>=8.0.0',
        ],
    },
)
