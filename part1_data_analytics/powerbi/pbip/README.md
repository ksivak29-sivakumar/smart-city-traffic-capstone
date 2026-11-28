# Power BI Project (.pbip)

Open `TrafficIntelligence.pbip` in Power BI Desktop (Windows). If it refuses: File > Options > Preview features > enable **Power BI Project (.pbip) save option** and **TMDL**, restart.

Contains the semantic model: the `traffic` table (Power Query M from `../power_query_transform.m`, with a `DataPath` parameter), 11 DAX measures in `_Measures`, and one empty report page.
1. Home > Transform data > Edit parameters: set `DataPath` to your copy of `Metro_Interstate_Traffic_Volume.csv`, then Refresh.
2. Build the four visuals and slicers from `../dashboard_build_guide.md` (4.2); expected values are in `../powerbi_verified_answers.json`.
3. File > Save as .pbix if you want a single file.

**Not verified:** I had no Power BI Desktop, so these files were written from the TMDL/PBIP specification and never opened. A syntax slip may need fixing on open; the fallback is the Advanced Editor route in the build guide.
