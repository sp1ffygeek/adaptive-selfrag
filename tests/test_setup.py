#!/usr/bin/env python
"""
Quick test to verify Dynamic Weight Learning setup.

This script tests that all components are properly installed and working.
"""

import sys
from pathlib import Path


def test_imports():
    """Test that all required packages can be imported."""
    print("📦 Testing imports...")

    required_packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('loguru', 'Loguru'),
        ('yaml', 'PyYAML'),
        ('pandas', 'Pandas'),
        ('tqdm', 'tqdm'),
        ('numpy', 'NumPy'),
    ]

    missing = []
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name} - MISSING")
            missing.append(name)

    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("   Install with: pip install -r requirements.txt")
        return False

    print("✅ All required packages installed\n")
    return True


def test_package():
    """Test that the package can be imported."""
    print("📦 Testing package import...")

    try:
        from adaptive_selfrag import (
            QueryFeatureExtractor,
            DynamicWeightPredictor,
            setup_logging
        )
        print("✅ Package imported successfully\n")
        return True
    except ImportError as e:
        print(f"❌ Failed to import package: {e}")
        print("   Try: pip install -e .")
        return False


def test_feature_extractor():
    """Test feature extraction."""
    print("🔍 Testing feature extraction...")
    print("   (First run will download ~80MB model from HuggingFace)")

    try:
        from adaptive_selfrag import QueryFeatureExtractor

        extractor = QueryFeatureExtractor()
        query = "What is machine learning?"
        features = extractor.get_feature_vector(query)

        print(f"✅ Feature extraction working")
        print(f"   Query: '{query}'")
        print(f"   Feature dimensions: {features.shape[0]}\n")
        return True, features.shape[0]

    except Exception as e:
        print(f"❌ Feature extraction failed: {e}\n")
        return False, None


def test_model():
    """Test model initialization and prediction."""
    print("🤖 Testing model initialization...")

    try:
        from adaptive_selfrag import (
            DynamicWeightPredictor,
            QueryFeatureExtractor
        )

        # Initialize
        extractor = QueryFeatureExtractor()
        query = "What is the capital of France?"
        features = extractor.get_feature_vector(query)

        model = DynamicWeightPredictor(input_dim=features.shape[0])
        print(f"✅ Model initialized")
        print(f"   Parameters: {model.get_num_parameters():,}\n")

        # Test prediction
        print("🎯 Testing prediction...")
        prediction = model.predict(features)

        print(f"✅ Prediction successful!")
        print(f"   Query: '{query}'")
        print(f"   Predictions:")
        print(f"     w_rel: {prediction.w_rel:.3f}")
        print(f"     w_sup: {prediction.w_sup:.3f}")
        print(f"     w_use: {prediction.w_use:.3f}")
        print(f"     threshold: {prediction.threshold:.3f}")
        print(f"     confidence: {prediction.confidence:.3f}\n")

        return True

    except Exception as e:
        print(f"❌ Model test failed: {e}\n")
        return False


def test_logging():
    """Test logging configuration."""
    print("📝 Testing logging...")

    try:
        from adaptive_selfrag import setup_logging
        from loguru import logger

        setup_logging(log_level="INFO", log_dir="logs")
        logger.info("Test log message")

        print("✅ Logging configured")
        print(f"   Log directory: logs/\n")
        return True

    except Exception as e:
        print(f"❌ Logging test failed: {e}\n")
        return False


def check_directories():
    """Check and create necessary directories."""
    print("📂 Checking directories...")

    directories = [
        'data/raw',
        'data/processed',
        'models/final',
        'models/checkpoints',
        'results',
        'logs',
        'configs'
    ]

    created = []
    for directory in directories:
        path = Path(directory)
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            created.append(directory)

    if created:
        print(f"✅ Created directories: {', '.join(created)}")
    else:
        print(f"✅ All directories exist")
    print()


def print_next_steps():
    """Print next steps for the user."""
    print("=" * 60)
    print("🎉 SETUP COMPLETE!")
    print("=" * 60)
    print("\n💡 Next Steps:\n")

    print("1️⃣  Create sample queries:")
    print("    cat > data/raw/queries.json << EOF")
    print('    ["What is AI?", "How does ML work?", "Explain quantum computing"]')
    print("    EOF\n")

    print("2️⃣  Collect training data:")
    print("    python -m adaptive_selfrag.main collect \\")
    print("        --queries data/raw/queries.json \\")
    print("        --output data/processed/training_data.json\n")

    print("3️⃣  Train the model:")
    print("    python -m adaptive_selfrag.main train \\")
    print("        --data data/processed/training_data.json \\")
    print("        --output models/final/ \\")
    print("        --epochs 20\n")

    print("4️⃣  Run predictions:")
    print("    python -m adaptive_selfrag.main predict \\")
    print("        --model models/final/best_model.pt \\")
    print('        --query "What is machine learning?"\n')

    print("5️⃣  Try interactive demo:")
    print("    python -m adaptive_selfrag.main demo --model models/final/best_model.pt\n")

    print("🎯 Alternative: Use the CLI shorthand:")
    print("    dwl-selfrag collect --queries data/raw/queries.json --output data/processed/training_data.json")
    print("    dwl-selfrag train --data data/processed/training_data.json --output models/final/")
    print('    dwl-selfrag predict --model models/final/best_model.pt --query "What is AI?"')
    print("    dwl-selfrag demo --model models/final/best_model.pt\n")

    print("📚 See SETUP_GUIDE.md for detailed instructions")
    print("=" * 60)


def main():
    """Run all tests."""
    print("=" * 60)
    print("🔧 Dynamic Weight Learning for Self-RAG - Setup Test")
    print("=" * 60)
    print()

    # Run tests
    tests_passed = []

    # Test imports
    tests_passed.append(test_imports())

    # Test package
    if tests_passed[-1]:
        tests_passed.append(test_package())
    else:
        print("⚠️  Skipping remaining tests due to import failures\n")
        return 1

    # Test components
    if tests_passed[-1]:
        tests_passed.append(test_logging())
        success, feature_dim = test_feature_extractor()
        tests_passed.append(success)

        if success:
            tests_passed.append(test_model())

    # Check directories
    check_directories()

    # Summary
    print("=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    print(f"Tests passed: {sum(tests_passed)}/{len(tests_passed)}")

    if all(tests_passed):
        print("Status: ✅ ALL TESTS PASSED\n")
        print_next_steps()
        return 0
    else:
        print("Status: ❌ SOME TESTS FAILED\n")
        print("Please fix the issues above before proceeding.")
        print("See SETUP_GUIDE.md for troubleshooting.\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())