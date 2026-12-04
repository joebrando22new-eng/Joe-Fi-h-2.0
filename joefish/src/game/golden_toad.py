"""Golden Toad geometry, from a 1366x768 capture. Re-confirm before trusting."""
GAME = {
    "region": [0, 115, 1366, 625],
    "cannon": (168, 575),
    "foreign": [(148, 15), (1188, 15), (1178, 575)],
    "hud": {"balance": [150, 555, 110, 30], "wager": [330, 555, 55, 32]},
    "hud_foreign": {
        "tl": {"balance": [150, 25, 110, 30], "wager": [335, 25, 55, 32]},
        "tr": {"balance": [1120, 25, 110, 30], "wager": [1005, 25, 55, 32]},
        "br": {"balance": [1200, 550, 110, 30], "wager": [1115, 550, 55, 32]},
    },
    "jackpot": [500, 15, 370, 60],
    "legend": {"vortex": [10, 272, 190, 36], "giant": [10, 338, 190, 40]},
    "banner": [180, 385, 1000, 40],
    "wager_minus": (312, 575),
    "wager_plus": (398, 575),
    "skill": (820, 565),
    "value_radius": 60,
    "provenance": "measured",
}
