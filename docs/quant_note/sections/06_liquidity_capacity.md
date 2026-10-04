## Liquidity and capacity

**What the book trades.** Median daily dollar volume in 2022-24 was {{vol.RRR.adv_usd_2022_24_median|usd}} in RRR, {{vol.BYD.adv_usd_2022_24_median|usd}} in BYD, {{vol.MGM.adv_usd_2022_24_median|usd}} in MGM and {{vol.WYNN.adv_usd_2022_24_median|usd}} in WYNN [@yfinance]. A weight-1 trade puts {{spec.base_notional|usd}} on each side over two names, so a {{spec.leg_notional|usd}} leg is {{vol.RRR.size_500k_pct_of_median_adv_2022_24|pp1}} of RRR's median daily volume but {{vol.WYNN.size_500k_pct_of_median_adv_2022_24|pp1}} of WYNN's: the thinnest leg sets cost and capacity (binding name: {{liq.patient.binding_name}}). A Sleeve A trade pays {{headline.A.cost_bps_is|f0}} bp of its long leg, far above the {{hs.MGM.median_eff_half_spread_bps|f1}} to {{hs.WYNN.median_eff_half_spread_bps|f1}} bp half-spread of MGM and WYNN, because impact grows with the square root of order size over volume [@toth2011; @bouchaud2018].

**One venue versus the market.** Nasdaq's bars carry {{vol.MGM.xnas_share_2022_24|pct0}} (MGM) to {{vol.RRR.xnas_share_2022_24|pct0}} (RRR) of consolidated volume [@databento_xnas], so minute bars time fills but cannot size them. About {{spec.dark_share_2023|pct0}} of U.S. share volume traded off exchange in 2023 [@gensler2024] ({{vol.MGM.off_exchange_share_2022_24_median|pct0}} to {{vol.WYNN.off_exchange_share_2022_24_median|pct0}} for these names [@finra_otc]); Regulation NMS forbids trading through a better displayed price elsewhere [@regnms]; a closing auction holds about a tenth of the day's volume [@nyse_closing; @nasdaq_cross; @tethys_auction]. We sampled ten-level books from every U.S. exchange that sells depth ({{liq.auction.n_days|int}} development days) and walked the book for orders of {{spec.walk_order_min|usd}} to {{spec.walk_order_max|usd}} per name.

::: cols 52:48
{{fig:capacity}}
|||
{{table:liquidity_deployable}}
:::

**Capital and capacity.** Sleeve A is invested on {{headline.A.exposure_is|pct0}} of sessions, so most capital idles and the book suits a satellite sleeve; the volatility target scales it by {{headline.in_sample.combined.vol_targeted.leverage_factor.mean|f1}} on average (cap {{headline.in_sample.combined.vol_targeted.leverage_factor.cap|f0}}, reached on {{headline.in_sample.combined.vol_targeted.leverage_factor.share_of_days_at_cap|pct0}} of days). @fig:capacity plots net Sharpe against base notional; @tab:liquidity_deployable gives the largest base notional per side each plan can deploy within {{spec.participation_cap|pct0}} of the volume it uses.

**Caveats.** Displayed depth is a lower bound for large orders, which are worked over time [@toth2011]; one exchange's book overstates cost; institutions' realized costs run well below square-root predictions [@frazzini2018], so our impact term is closer to an upper bound. Borrow is assumed, not measured.
