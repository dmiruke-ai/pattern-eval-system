# Documentation

Complete documentation for the Pattern Interpretability Dashboard.

## Files

### 1. DASHBOARD_USER_GUIDE.md
**Format**: Markdown
**Size**: ~35 KB
**Pages**: ~40 pages (when converted)

**Complete user guide covering**:
- Introduction and overview
- Getting started
- Page-by-page walkthrough
- Interpreting results
- Troubleshooting
- Appendices

**Best For**:
- Online reading
- GitHub rendering
- Easy searching (Ctrl+F)
- Copy-paste examples

**Open in**:
- Any text editor
- Markdown viewer
- GitHub web interface

---

### 2. DASHBOARD_USER_GUIDE.pdf
**Format**: PDF
**Size**: ~106 KB
**Pages**: ~40 pages

**Complete user guide with**:
- Professional formatting
- Table of contents (clickable)
- Section numbering
- Syntax-highlighted code blocks
- Tables and charts

**Best For**:
- Printing
- Offline reading
- Professional presentations
- Archival documentation

**Open in**:
- Adobe Reader
- Any PDF viewer
- Web browser

**Note**: Some emojis may not render (LaTeX limitation)

---

## Quick Access

**Markdown**:
```bash
# Read in terminal
cat docs/DASHBOARD_USER_GUIDE.md

# Open in editor
nano docs/DASHBOARD_USER_GUIDE.md
vim docs/DASHBOARD_USER_GUIDE.md

# View on GitHub
https://github.com/mirdattamir/pattern-eval-system/blob/master/docs/DASHBOARD_USER_GUIDE.md
```

**PDF**:
```bash
# Open PDF (Linux)
xdg-open docs/DASHBOARD_USER_GUIDE.pdf

# Open PDF (macOS)
open docs/DASHBOARD_USER_GUIDE.pdf

# Copy to Downloads
cp docs/DASHBOARD_USER_GUIDE.pdf ~/Downloads/
```

---

## Regenerating PDF

If you update the Markdown file:

```bash
# Regenerate PDF
pandoc docs/DASHBOARD_USER_GUIDE.md \
  -o docs/DASHBOARD_USER_GUIDE.pdf \
  --pdf-engine=xelatex \
  --toc \
  --toc-depth=3 \
  --number-sections \
  -V geometry:margin=1in \
  -V fontsize=11pt \
  -V documentclass=report \
  -V colorlinks=true \
  -V linkcolor=blue \
  -V urlcolor=blue \
  --metadata title="Pattern Interpretability Dashboard - User Guide" \
  --metadata author="Pattern-Eval-System Team" \
  --metadata date="$(date +%Y-%m-%d)"
```

**Requirements**:
- `pandoc` (document converter)
- `xelatex` (PDF engine, from texlive)

**Install on Ubuntu/Debian**:
```bash
sudo apt-get install pandoc texlive-xetex
```

---

## Table of Contents

The user guide covers:

### 1. Introduction (Pages 1-3)
- What is the dashboard
- Why use it
- Key benefits

### 2. Getting Started (Pages 4-5)
- System requirements
- Accessing the dashboard
- Status indicators

### 3. Dashboard Overview (Pages 6-8)
- Layout structure
- Color coding system
- Navigation

### 4. Page 1: Overview (Pages 9-12)
- Key metrics cards
- Score gauges
- Key findings
- Recommendations

### 5. Page 2: Retrieval (Pages 13-16)
- Summary metrics
- Pattern scores chart
- Details table

### 6. Page 3: Composition (Pages 17-21)
- Graph metrics
- Interactive visualization
- Validation status

### 7. Page 4: Behavioral Analysis (Pages 22-28)
- Hallucination detection
- Sycophancy measurement
- Constraint adherence

### 8. Page 5: Experiments (Pages 29-33)
- Experiment overview
- Delta metrics
- Control vs Treatment

### 9. Interpreting Results (Pages 34-36)
- System health assessment
- What's working
- What needs attention
- Action plan

### 10. Troubleshooting (Pages 37-39)
- Common issues
- Error messages
- Getting help

### 11. Appendices (Pages 40+)
- Data sources
- Keyboard shortcuts
- Metrics glossary
- Technology stack
- Version history

---

## Document Statistics

**Markdown Version**:
- Lines: ~1,100
- Words: ~12,000
- Characters: ~35,000
- Code blocks: 50+
- Tables: 20+
- Sections: 60+

**PDF Version**:
- Pages: ~40
- Size: 106 KB
- Table of Contents: Yes
- Numbered Sections: Yes
- Hyperlinks: Active

---

## Contributing

To improve the documentation:

1. Edit `DASHBOARD_USER_GUIDE.md`
2. Regenerate PDF with command above
3. Test both versions
4. Commit changes

---

## License

Part of the Pattern-Eval-System project.

---

**Last Updated**: April 25, 2026
**Version**: 1.0
