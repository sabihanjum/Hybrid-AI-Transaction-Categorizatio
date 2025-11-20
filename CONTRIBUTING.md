# Contributing Guidelines

Thank you for your interest in contributing to the Hybrid AI Transaction Categorization project!

## How to Contribute

### Reporting Issues
- Use GitHub Issues to report bugs or suggest features
- Provide clear reproduction steps for bugs
- Include system information (OS, Python version)

### Code Contributions

1. **Fork the repository**
   ```bash
   git clone https://github.com/yourusername/transaction-categorization.git
   cd transaction-categorization
   ```

2. **Create a branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make your changes**
   - Follow existing code style
   - Add tests for new features
   - Update documentation

4. **Test your changes**
   ```bash
   pytest tests/ -v
   python evaluation/evaluate.py
   ```

5. **Commit with semantic messages**
   ```bash
   git commit -m "feat: add new category support"
   git commit -m "fix: correct confidence calculation"
   git commit -m "docs: update README examples"
   ```

6. **Push and create PR**
   ```bash
   git push origin feature/your-feature-name
   ```

## Code Style

- Follow PEP 8 for Python code
- Use type hints for function signatures
- Add docstrings for public functions
- Keep functions focused and small
- Use meaningful variable names

## Testing

- Write unit tests for new features
- Ensure all tests pass before submitting PR
- Aim for >80% code coverage

## Documentation

- Update README.md for user-facing changes
- Update ASSUMPTIONS.md for design decisions
- Add docstrings for new functions
- Include examples in documentation

## Areas for Contribution

### High Priority
- [ ] Multi-language support (Hindi, regional languages)
- [ ] Real transaction dataset integration
- [ ] Improved explainability (full SHAP integration)
- [ ] Active learning for feedback prioritization
- [ ] Performance optimizations

### Medium Priority
- [ ] Hierarchical category support
- [ ] Temporal pattern detection
- [ ] Amount-based features (optional)
- [ ] A/B testing framework
- [ ] Model versioning

### Low Priority
- [ ] Additional ML models (XGBoost, Neural Networks)
- [ ] Web UI improvements
- [ ] Mobile app integration
- [ ] Cloud deployment guides

## Questions?

Open an issue or reach out to the maintainers.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
