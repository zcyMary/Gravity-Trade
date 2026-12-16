"""Definitions for prepared variables and train-fitted remoteness inputs."""

# Each tuple gives the definition, unit, CEPII V202211 fields, and construction.
FEATURE_METADATA = {
    "pair_id": (
        "Undirected country pair key",
        "ISO3 pair",
        "iso3_o, iso3_d",
        "Sort the two codes and join them with a pipe.",
    ),
    "iso3_o": (
        "Exporter ISO3 identifier",
        "ISO3 code",
        "iso3_o",
        "Retain the source code for the pair key, LightGBM remoteness and GLM "
        "country effects.",
    ),
    "iso3_d": (
        "Importer ISO3 identifier",
        "ISO3 code",
        "iso3_d",
        "Retain the source code for the pair key, LightGBM remoteness and GLM "
        "country effects.",
    ),
    "tradeflow_baci": (
        "Observed positive bilateral merchandise exports",
        "current thousand USD",
        "tradeflow_baci",
        "Keep positive observed directed exports.",
    ),
    "log_trade": (
        "Prediction target on the log scale",
        "natural log of current thousand USD",
        "tradeflow_baci",
        "Take the natural logarithm of positive exports.",
    ),
    "log_dist": (
        "Bilateral geographic distance",
        "natural log of km",
        "dist",
        "Take the natural logarithm of positive distance.",
    ),
    "time_gap": (
        "Absolute difference between country time offsets",
        "hours",
        "gmt_offset_2020_o, gmt_offset_2020_d",
        "Subtract the two offsets and take the absolute value.",
    ),
    "year": (
        "Trade reference year",
        "calendar year",
        "year",
        "Use source year; one-hot encoded in the spline GLM.",
    ),
    "contig": (
        "Countries share a land boundary",
        "indicator",
        "contig",
        "Retain CEPII's zero/one flag.",
    ),
    "comlang_off": (
        "Countries share an official language",
        "indicator",
        "comlang_off",
        "Retain CEPII's zero/one flag.",
    ),
    "comlang_ethno": (
        "Countries share a language spoken by at least 9% of their populations",
        "indicator",
        "comlang_ethno",
        "Retain CEPII's zero/one flag.",
    ),
    "comcol": (
        "Countries had a common colonizer after 1945",
        "indicator",
        "comcol",
        "Retain CEPII's zero/one flag.",
    ),
    "col45": (
        "Countries had a colonial relationship after 1945",
        "indicator",
        "col45",
        "Retain CEPII's zero/one flag.",
    ),
    "col_dep": (
        "One country is currently a dependency of the other",
        "indicator",
        "col_dep",
        "Retain CEPII's zero/one flag.",
    ),
    "heg_o": (
        "Exporter was the coloniser (hegemon) of the importer",
        "indicator",
        "heg_o",
        "Retain CEPII's zero/one flag.",
    ),
    "heg_d": (
        "Importer was the coloniser (hegemon) of the exporter",
        "indicator",
        "heg_d",
        "Retain CEPII's zero/one flag.",
    ),
    "sibling_ever": (
        "Countries were historically part of the same political entity",
        "indicator",
        "sibling_ever",
        "Retain CEPII's historical flag.",
    ),
    "sibling": (
        "Countries are currently part of the same political entity",
        "indicator",
        "sibling",
        "Retain CEPII's zero/one flag.",
    ),
    "comrelig": (
        "Similarity of the partners' religious composition",
        "index",
        "comrelig",
        "Retain the source index; flag missing values in the pipeline.",
    ),
    "comleg_posttrans": (
        "Countries have the same legal origin after transition",
        "indicator",
        "comleg_posttrans",
        "Retain CEPII's zero/one flag.",
    ),
    "comleg_pretrans": (
        "Countries had the same legal origin before transition",
        "indicator",
        "comleg_pretrans",
        "Retain CEPII's zero/one flag.",
    ),
    "fta_wto": (
        "Trade agreement recorded by the WTO",
        "indicator",
        "fta_wto",
        "Retain CEPII's zero/one flag.",
    ),
    "diplo_disagreement": (
        "Political distance based on UN voting",
        "index",
        "diplo_disagreement",
        "Retain the source index; flag missing values in the pipeline.",
    ),
}
for side, role, partner in (("o", "Exporter", "d"), ("d", "Importer", "o")):
    FEATURE_METADATA.update(
        {
            f"log_gdp_{side}_lag": (
                f"{role} gross domestic product in the prior year",
                "natural log of current thousand USD",
                f"gdp_{side}, country_id_{side}, year",
                "Match the country ID and exact prior calendar year; log positive GDP.",
            ),
            f"log_pop_{side}_lag": (
                f"{role} population in the prior year",
                "natural log of thousands of people",
                f"pop_{side}, country_id_{side}, year",
                "Match the country ID and exact prior calendar year; "
                "log positive population.",
            ),
            f"legal_new_{side}": (
                f"{role} legal origin after transition",
                "category code",
                f"legal_new_{side}",
                "Retain source code; encode a missing origin as unknown.",
            ),
            f"legal_old_{side}": (
                f"{role} legal origin before transition",
                "category code",
                f"legal_old_{side}",
                "Retain source code; encode a missing origin as unknown.",
            ),
            f"remoteness_{side}": (
                f"{role} economic remoteness from trading partners",
                "GDP-weighted natural log of km",
                f"iso3_{side}, dist, gdp_{partner}, year",
                "Fit a partner lagged-GDP-weighted mean of log distances on "
                "training links; use the training median for unseen codes.",
            ),
            **{
                f"{membership}_{side}": (
                    f"{role} membership in {organization}",
                    "indicator",
                    f"{membership}_{side}",
                    "Retain CEPII's membership flag.",
                )
                for membership, organization in (
                    ("gatt", "GATT"),
                    ("wto", "WTO"),
                    ("eu", "the EU"),
                )
            },
        }
    )
