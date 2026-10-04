<!-- Section 2 of the note. Long version, every source, and the script behind the {{econ.*}} numbers: docs/thesis_sections/economic_foundation.md (Parts B and C). -->
## Data and innovation

Every input is point-in-time: it carries the date it became public, and development ends {{cfg.dev_end|date}}. A library of {{data.n_factors|int}} factors is read only through an as-of function.

| Source | Frequency | Public lag | Role |
|---|---|---|---|
| FAA OPSNET [@faa_opsnet] | daily; three Las Vegas airports and national | 20th of the next month | crowd signal; national control |
| FAA TFMSC [@faa_tfmsc] | daily, by aircraft type | up to 31 days [@faa_tfmsc_help] | whale signal; casino-plane model |
| NGCB reports [@ngcb_gri] | monthly Strip win by game | about a month; date printed on each report | targets; Sleeve C; exits |
| Prices: Yahoo [@yfinance], Databento [@databento_xnas] | daily; minute bars, order books | same day | fills, costs, capacity |
| TSA [@tsa_archive], Harry Reid [@harryreid], LVCVA [@lvcva], NJ DGE [@nj_dge], SEC filings | daily to quarterly | own release date | regime rules; online share |
| OpenSky [@opensky2014], adsb.lol [@adsblol], FAA registry [1] | eleven eight-day windows | training only | casino-plane model |
Table: Inputs, frequency, when each becomes public, and use.

**What is new.**

1. **Aviation counts as a gaming nowcast.** Earlier aircraft studies follow one firm's own jets: CEO trips [2], investor roadshows [3], merger visits [4]. We net all air-taxi and general-aviation operations at three Las Vegas airports against the national trend to nowcast a statistic a regulator publishes later; we found no published use for casino stocks.
2. **A casino-plane classifier.** Fourteen labelling rules vote on whether each observed visit looks like a casino trip, a label model [5] combines them [6] and a classifier re-weights FAA arrivals back to 2015; a second model recovers length of stay from aggregate counts. It is scored against its own labels (partly circular), and its correlation with baccarat handle growth is {{econ.casino_plane.r_index_bacc|f2}} against {{econ.casino_plane.r_longrange_bacc|f2}} for the plain long-range signal, so it is a variant (D11).
3. **A regime rule from policy events, not prices.** COVID was a black swan, so no VIX: the book stays flat while Nevada's closure, or the later of its distancing limits and the US international air-travel limits, applies (D48); a frozen-baseline TSA detector is the real-time variant.
4. **Pre-registration as method.** A dated plan [7], a holdout boundary enforced in code, every variant charged to the deflated Sharpe ratio [@bailey2014], a {{spec.n_audit_areas|int}}-area look-ahead audit, one holdout run.
5. **Heavy checking.** A GPU-accelerated sweep of {{sweep.n_cells|int}} cells, a multi-venue order-book study of capacity, and a Python and C++ trainer written twice from one specification.

## References

[1] Federal Aviation Administration, Civil Aviation Registry, "Releasable Aircraft Database" (a current snapshot, not a historical registry). https://registry.faa.gov/database/ReleasableAircraft.zip. Accessed 2026-10-03.

[2] Yermack, D. (2014). "Tailspotting: Identifying and profiting from CEO vacation trips." *Journal of Financial Economics*, 113(2), 252-269. DOI: 10.1016/j.jfineco.2014.04.008. https://econpapers.repec.org/RePEc:eee:jfinec:v:113:y:2014:i:2:p:252-269. Accessed 2026-10-03.

[3] Bushee, B. J., Gerakos, J., & Lee, L. F. (2018). "Corporate jets and private meetings with investors." *Journal of Accounting and Economics*, 65(2-3), 358-379. DOI: 10.1016/j.jacceco.2018.01.005. https://econpapers.repec.org/RePEc:eee:jaecon:v:65:y:2018:i:2:p:358-379. Accessed 2026-10-03.

[4] Strohmeier, M., Smith, M., Lenders, V., & Martinovic, I. (2018). "The Real First Class? Inferring Confidential Corporate Mergers and Government Relations from Air Traffic Communication." *2018 IEEE European Symposium on Security and Privacy (EuroS&P)*. DOI: 10.1109/EuroSP.2018.00016. https://lenders.ch/publications/conferences/eurosp18.pdf. Accessed 2026-10-03.

[5] Dawid, A. P., & Skene, A. M. (1979). "Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm." *Journal of the Royal Statistical Society, Series C (Applied Statistics)*, 28(1), 20-28. DOI: 10.2307/2346806. Accessed 2026-10-03.

[6] Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). "Snorkel: Rapid Training Data Creation with Weak Supervision." *Proceedings of the VLDB Endowment*, 11(3), 269-282. DOI: 10.14778/3157794.3157797. Accessed 2026-10-03.

[7] Olken, B. A. (2015). "Promises and Perils of Pre-analysis Plans." *Journal of Economic Perspectives*, 29(3), 61-80. DOI: 10.1257/jep.29.3.61. https://www.aeaweb.org/articles?id=10.1257/jep.29.3.61. Accessed 2026-10-03.
