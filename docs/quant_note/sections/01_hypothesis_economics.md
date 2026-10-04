<!-- Section 1 of the note. Long version, every source, and the script behind the {{econ.*}} numbers: docs/thesis_sections/economic_foundation.md (Parts A and C). -->
## Hypothesis and economic foundation

> **H1 (pre-registered 2026-10-03 in `notes/ANALYSIS_PLAN.md`, before any trading or event-study result).** Heavy private-jet traffic into Las Vegas signals heavy high-end gambling before the Nevada Gaming Control Board (NGCB) reports it, so a dollar-neutral position long MGM and Wynn and short Red Rock and Boyd, sized by Las Vegas private-aircraft growth in excess of the national trend, earns a positive return after costs between the FAA and NGCB releases. **H0:** it earns nothing distinguishable from zero. **H2** (Sleeve C): baccarat hold is luck around a stable mean, so a lucky NGCB print reverses.

1. **Jets mark rich visitors.** Casinos fly their best customers privately (Wynn runs two Gulfstream jets [1]); 882 private planes came for Super Bowl LVIII weekend [2].
2. **They play baccarat, the volatile game:** {{econ.bacc.share|pct0}} of Strip win but {{econ.bacc.var_share|pct0}} of the variance of its year-on-year change; in the NGCB analyst's words, "a handful of customers" play "to a level that moves the needle" [3]. Jets can forecast volume, not hold luck, which swings win as much (${{econ.bacc.handle_growth_sd_usd_m|f0}} and ${{econ.bacc.luck_sd_usd_m|f0}} million per standard deviation).
3. **The Strip drives earnings:** {{econ.mix.mgm_strip_2023|pct0}} of MGM's and {{econ.mix.wynn_lv_2023|pct0}} of Wynn's FY2023 revenue [4][5], against {{econ.mix.rrr_lv_2023|pct0}} of Red Rock's from "primarily Las Vegas residents" [6]; Boyd is {{econ.mix.byd_locals_2023|pct0}} Las Vegas Locals [7]. Shorting the locals cancels market and local-economy moves.
4. **The signal is public first:** the FAA finalises a month's counts on the 20th of the next month [8], a median {{econ.lead.ops_median|f0}} days (quartiles {{econ.lead.ops_q1|f0}} and {{econ.lead.ops_q3|f0}}; all {{data.n_release_months|int}} months; @fig:mechanism b) before the NGCB report. TFMSC aircraft-type counts take up to 31 days [@faa_tfmsc_help], so the whale signal (Sleeve B) leads only if live ADS-B counts replace them, a labelled assumption.
5. **The market then reprices:** tested in Results, not assumed.

**Why a gap can exist.** Costly information need not be fully priced [9]; this government table is aggregated and lagged, and a sell-side casino-traffic model leaves luxury properties out because large play is volatile [10]. A week of timing in four stocks is too small for large arbitrageurs [11]. H2's gap is thinner: operators have published hold-normalized earnings [14].

**Limits.** The hedge tilts toward the Strip without isolating it: Macau is {{econ.mix.wynn_macau_2023|pct0}} of Wynn's and {{econ.mix.mgm_china_2023|pct0}} of MGM's revenue [4][5] and stays unhedged. Las Vegas Sands is out (no Las Vegas resort since 2022 [12]). Nevada permits online poker but not casino games [13], and the COVID closure ({{spec.closure_start|date}} to {{spec.closure_end|date}} [@ngcb_notice_2020_19; @nv_directive021]) is handled by a pre-registered trade = 0 rule (Method).

**H1 is not supported if** the out-of-sample net Sharpe ratio (one holdout run) is not positive; the in-sample t-statistic is below {{spec.t_weak|g}}; a placebo (other airports, a non-Vegas pair, shifted timing) matches the signal; or the whale arm earns nothing under official TFMSC timing.

{{fig:mechanism}}

## References

[1] Stutz, H. (2023, January 11; updated January 22). "Private jet companies look to expand Las Vegas presence with casino customers." *The Nevada Independent*. https://thenevadaindependent.com/article/private-jet-companies-look-to-expand-las-vegas-presence-with-casino-customers. Accessed 2026-10-03.

[2] "Hundreds of private jets landed in Las Vegas for the Super Bowl." *The Boston Globe*, 2024-02-14 (counts from the business flight tracker WINGX). https://www.bostonglobe.com/2024/02/14/science/private-jets-in-las-vegas/. Accessed 2026-10-03.

[3] Stutz, H. (2025, March 12). "Longtime Nevada gaming regulator hanging up the calculator after 4 decades in industry." *The Nevada Independent*. https://thenevadaindependent.com/article/longtime-nevada-gaming-regulator-hanging-up-the-calculator-after-4-decades-in-industry. Accessed 2026-10-03.

[4] MGM Resorts International, Form 10-K for the fiscal year ended 2023-12-31, filed 2024-02-23, SEC accession 0000789570-24-000005. https://www.sec.gov/Archives/edgar/data/789570/000078957024000005/mgm-20231231.htm. Accessed 2026-10-03.

[5] Wynn Resorts, Limited, Form 10-K for the fiscal year ended 2023-12-31, filed 2024-02-23, SEC accession 0001174922-24-000046. https://www.sec.gov/Archives/edgar/data/1174922/000117492224000046/wynn-20231231.htm. Accessed 2026-10-03.

[6] Red Rock Resorts, Inc., Form 10-K for the fiscal year ended 2023-12-31, filed 2024-02-21, SEC accession 0001653653-24-000004. https://www.sec.gov/Archives/edgar/data/1653653/000165365324000004/rrr-20231231.htm. Accessed 2026-10-03.

[7] Boyd Gaming Corporation, Form 10-K for the fiscal year ended 2023-12-31, filed 2024-02-26, SEC accession 0001437749-24-005525. https://www.sec.gov/Archives/edgar/data/906553/000143774924005525/bgc20231231_10k.htm. Accessed 2026-10-03.

[8] Federal Aviation Administration, ASPMHelp. "Operations Network (OPSNET)." n.d. https://www.aspm.faa.gov/aspmhelp/index/Operations_Network_%28OPSNET%29.html. Accessed 2026-10-03.

[9] Grossman, S. J., & Stiglitz, J. E. (1980). "On the Impossibility of Informationally Efficient Markets." *American Economic Review*, 70(3), 393-408. https://ideas.repec.org/a/aea/aecrev/v70y1980i3p393-408.html. Accessed 2026-10-03.

[10] McKee, D. (2025, November 6). "Casino traffic portends October revenue boost, J.P. Morgan analyst says." *CDC Gaming Reports*. https://cdcgaming.com/analyst-casino-traffic-portends-october-revenue-boost/. Accessed 2026-10-03.

[11] Shleifer, A., & Vishny, R. W. (1997). "The Limits of Arbitrage." *The Journal of Finance*, 52(1), 35-55. DOI: 10.1111/j.1540-6261.1997.tb03807.x. https://ideas.repec.org/a/bla/jfinan/v52y1997i1p35-55.html. Accessed 2026-10-03.

[12] Las Vegas Sands Corp., Exhibit 99.1 to Form 8-K, "Sands Completes Sale of The Venetian Resort in Las Vegas," 2022-02-23, SEC accession 0001300514-22-000023. https://www.sec.gov/Archives/edgar/data/1300514/000130051422000023/lvs_ex991x02232022.htm. Accessed 2026-10-03.

[13] Nevada Gaming Commission and Nevada Gaming Control Board. *Regulation 5A, Operation of Interactive Gaming* (Rev. 02/26), section 5A.140 "Acceptance of Wagers". https://www.gaming.nv.gov/contentassets/d6342a488e944e6aa02337fa9d3c94e5/regulation-5a-as-of-02-26.pdf. Accessed 2026-10-03.

[14] Las Vegas Sands Corp., Exhibit 99.1 to Form 8-K, "Las Vegas Sands Reports First Quarter 2019 Results" (quarter ended 2019-03-31), SEC accession 0001300514-19-000039. https://www.sec.gov/Archives/edgar/data/1300514/000130051419000039/lvs_ex991x03312019.htm. Accessed 2026-10-03.
