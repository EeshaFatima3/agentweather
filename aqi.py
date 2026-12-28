# Upper limit of each concentration band, with its AQI range
PM25 = [(9.0, 0, 50), (35.4, 51, 100), (55.4, 101, 150),
        (125.4, 151, 200), (225.4, 201, 300), (325.4, 301, 500)]
PM10 = [(54, 0, 50), (154, 51, 100), (254, 101, 150),
        (354, 151, 200), (424, 201, 300), (604, 301, 500)]


def sub_index(value, table, step):
    low = 0.0
    for high, aqi_low, aqi_high in table:
        if value < high + step:
            value = min(value, high)
            return round(aqi_low + (max(value - low, 0) / (high - low))
                         * (aqi_high - aqi_low))
        low = high + step
    return 500


def us_aqi(pm2_5, pm10):
    return max(sub_index(pm2_5, PM25, 0.1), sub_index(pm10, PM10, 1))