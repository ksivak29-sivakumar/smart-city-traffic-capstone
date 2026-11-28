// Power Query (M) - paste into Power BI Desktop > Transform data > Home > Advanced Editor. Fix the file path.
let
    Source        = Csv.Document(File.Contents("C:\Users\ksiva\Downloads\smart-city-traffic-capstone\data\raw\Metro_Interstate_Traffic_Volume.csv"),
                        [Delimiter = ",", Columns = 9, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted      = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed         = Table.TransformColumnTypes(Promoted, {
                        {"holiday", type text}, {"temp", type number}, {"rain_1h", type number}, {"snow_1h", type number},
                        {"clouds_all", Int64.Type}, {"weather_main", type text}, {"weather_description", type text},
                        {"date_time", type datetime}, {"traffic_volume", Int64.Type}}, "en-US"),
    HolidayFilled = Table.ReplaceValue(Typed, null, "None", Replacer.ReplaceValue, {"holiday"}),
    AddHour       = Table.AddColumn(HolidayFilled, "Hour", each Time.Hour([date_time]), Int64.Type),
    AddDate       = Table.AddColumn(AddHour, "Date", each DateTime.Date([date_time]), type date),
    AddYear       = Table.AddColumn(AddDate, "Year", each Date.Year([date_time]), Int64.Type),
    AddTempC      = Table.AddColumn(AddYear, "Temp_C", each Number.Round([temp] - 273.15, 2), type number),
    AddCategory   = Table.AddColumn(AddTempC, "Traffic_Category",
                        each if [traffic_volume] < 4500 then "Low" else if [traffic_volume] <= 5500 then "Medium" else "High", type text),
    AddSensorFlag = Table.AddColumn(AddCategory, "Temp_Sensor_Fault", each [temp] <= 0, type logical)
in
    AddSensorFlag
