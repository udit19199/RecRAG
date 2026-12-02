Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 4 items.

=== ITEM id=2f2c2edfae5d1028 ===
Gold sentences and facts:
Sentence 0: ( hide ) Climate data for The South Pole Month Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec Year Record high ° C ( ° F ) − 14.4 ( 6.1 ) − 20.6 ( − 5.1 ) − 26.7 ( − 16.1 ) − 27.8 ( − 18 ) − 25.1 ( − 13.2 ) − 28.8 ( − 19.8 ) − 33.9 ( − 29 ) − 32.8 ( − 27 ) − 29.3 ( − 20.7 ) − 25.1 ( − 13.2 ) − 18.9 ( − 2 ) − 12.3 ( 9.9 ) − 12.3 ( 9.9 ) Average high ° C ( ° F ) − 26.0 ( − 14.8 ) − 37.9 ( − 36.2 ) − 49.6 ( − 57.3 ) − 53.0 ( − 63.4 ) − 53.6 ( − 64.5 ) − 54.5 ( − 66.1 ) − 55.2 ( − 67.4 ) − 54.9 ( − 66.8 ) − 54.4 ( − 65.9 ) − 48.4 ( − 55.1 ) − 36.2 ( − 33.2 ) − 26.3 ( − 15.3 ) − 45.8 ( − 50.4 ) Daily mean ° C ( ° F ) − 28.4 ( − 19.1 ) − 40.9 ( − 41.6 ) − 53.7 ( − 64.7 ) − 57.8 ( − 72 ) − 58.0 ( − 72.4 ) − 58.9 ( − 74 ) − 59.8 ( − 75.6 ) − 59.7 ( − 75.5 ) − 59.1 ( − 74.4 ) − 51.6 ( − 60.9 ) − 38.2 ( − 36.8 ) − 28.0 ( − 18.4 ) − 49.5 ( − 57.1 ) Average low ° C ( ° F ) − 29.6 ( − 21.3 ) − 43.1 ( − 45.6 ) − 56.8 ( − 70.2 ) − 60.9 ( − 77.6 ) − 61.5 ( − 78.7 ) − 62.8 ( − 81 ) − 63.4 ( − 82.1 ) − 63.2 ( − 81.8 ) − 61.7 ( − 79.1 ) − 54.3 ( − 65.7 ) − 40.1 ( − 40.2 ) − 29.1 ( − 20.4 ) − 52.2 ( − 62 ) Record low ° C ( ° F ) − 41.1 ( − 42 ) − 58.9 ( − 74 ) − 71.1 ( − 96 ) − 75.0 ( − 103 ) − 78.3 ( − 108.9 ) − 82.8 ( − 117 ) − 80.6 ( − 113.1 ) − 79.3 ( − 110.7 ) − 79.4 ( − 110.9 ) − 72.0 ( − 97.6 ) − 55.0 ( − 67 ) − 41.1 ( − 42 ) − 82.8 ( − 117 ) Average precipitation mm ( inches ) 0.3 ( 0.012 ) 0.6 ( 0.024 ) 0.2 ( 0.008 ) 0.1 ( 0.004 ) 0.2 ( 0.008 ) 0.1 ( 0.004 ) Trace Trace 0.1 ( 0.004 ) 0.1 ( 0.004 ) 0.1 ( 0.004 ) 0.3 ( 0.012 ) 2.3 ( 0.091 ) Average precipitation days ( ≥ 0.1 mm ) 0.2 0.3 0.2 0.0 0.2 0.1 0.0 0.0 0.1 0.1 0.1 0.3 1.6 Average snowy days 22.0 19.6 13.6 11.4 17.2 17.3 18.2 17.5 11.7 16.7 16.9 20.6 203.0 Mean monthly sunshine hours 406.1 497.2 195.3 0.0 0.0 0.0 0.0 0.0 34.1 390.6 558.0 616.9 2,698.2 Mean daily sunshine hours 13.1 17.6 6.3 0.0 0.0 0.0 0.0 0.0 1.1 12.6 18.6 19.9 7.4 Source # 1 : Pogoda.ru.net ( temperatures , 1981 -- 2010 , extremes 1957 -- present ) Source # 2 : Deutscher Wetterdienst ( precipitation 1957 -- 1988 and sun 1978 -- 1993 ) , NOAA ( snowy days data , 1961 -- 1988 )
  Fact 0.0: The climate data table is for The South Pole.
  Fact 0.1: The record high temperatures at The South Pole in degrees Celsius (Fahrenheit) are -14.4 (6.1) in January, -20.6 (-5.1) in February, -26.7 (-16.1) in March, -27.8 (-18) in April, -25.1 (-13.2) in May, -28.8 (-19.8) in June, -33.9 (-29) in July, -32.8 (-27) in August, -29.3 (-20.7) in September, -25.1 (-13.2) in October, -18.9 (-2) in November and -12.3 (9.9) in December.
  Fact 0.2: The record high temperature for the year at The South Pole is -12.3 (9.9) degrees Celsius (Fahrenheit).
  Fact 0.3: The average high temperatures at The South Pole in degrees Celsius (Fahrenheit) are -26.0 (-14.8) in January, -37.9 (-36.2) in February, -49.6 (-57.3) in March, -53.0 (-63.4) in April, -53.6 (-64.5) in May, -54.5 (-66.1) in June, -55.2 (-67.4) in July, -54.9 (-66.8) in August, -54.4 (-65.9) in September, -48.4 (-55.1) in October, -36.2 (-33.2) in November and -26.3 (-15.3) in December.
  Fact 0.4: The average high temperature for the year at The South Pole is -45.8 (-50.4) degrees Celsius (Fahrenheit).
  Fact 0.5: The daily mean temperatures at The South Pole in degrees Celsius (Fahrenheit) are -28.4 (-19.1) in January, -40.9 (-41.6) in February, -53.7 (-64.7) in March, -57.8 (-72) in April, -58.0 (-72.4) in May, -58.9 (-74) in June, -59.8 (-75.6) in July, -59.7 (-75.5) in August, -59.1 (-74.4) in September, -51.6 (-60.9) in October, -38.2 (-36.8) in November and -28.0 (-18.4) in December.
  Fact 0.6: The daily mean temperature for the year at The South Pole is -49.5 (-57.1) degrees Celsius (Fahrenheit).
  Fact 0.7: The average low temperatures at The South Pole in degrees Celsius (Fahrenheit) are -29.6 (-21.3) in January, -43.1 (-45.6) in February, -56.8 (-70.2) in March, -60.9 (-77.6) in April, -61.5 (-78.7) in May, -62.8 (-81) in June, -63.4 (-82.1) in July, -63.2 (-81.8) in August, -61.7 (-79.1) in September, -54.3 (-65.7) in October, -40.1 (-40.2) in November and -29.1 (-20.4) in December.
  Fact 0.8: The average low temperature for the year at The South Pole is -52.2 (-62) degrees Celsius (Fahrenheit).
  Fact 0.9: The record low temperatures at The South Pole in degrees Celsius (Fahrenheit) are -41.1 (-42) in January, -58.9 (-74) in February, -71.1 (-96) in March, -75.0 (-103) in April, -78.3 (-108.9) in May, -82.8 (-117) in June, -80.6 (-113.1) in July, -79.3 (-110.7) in August, -79.4 (-110.9) in September, -72.0 (-97.6) in October, -55.0 (-67) in November and -41.1 (-42) in December.
  Fact 0.10: The record low temperature for the year at The South Pole is -82.8 (-117) degrees Celsius (Fahrenheit).
  Fact 0.11: The average precipitation at The South Pole in millimeters (inches) is 0.3 (0.012) in January, 0.6 (0.024) in February, 0.2 (0.008) in March, 0.1 (0.004) in April, 0.2 (0.008) in May, 0.1 (0.004) in June, Trace in July, Trace in August, 0.1 (0.004) in September, 0.1 (0.004) in October, 0.1 (0.004) in November and 0.3 (0.012) in December.
  Fact 0.12: The average precipitation for the year at The South Pole is 2.3 (0.091) millimeters (inches).
  Fact 0.13: The average number of days with precipitation of at least 0.1 mm at The South Pole is 0.2 in January, 0.3 in February, 0.2 in March, 0.0 in April, 0.2 in May, 0.1 in June, 0.0 in July, 0.0 in August, 0.1 in September, 0.1 in October, 0.1 in November and 0.3 in December.
  Fact 0.14: The average number of days with precipitation of at least 0.1 mm at The South Pole is 1.6 for the year.
  Fact 0.15: The average number of snowy days at The South Pole is 22.0 in January, 19.6 in February, 13.6 in March, 11.4 in April, 17.2 in May, 17.3 in June, 18.2 in July, 17.5 in August, 11.7 in September, 16.7 in October, 16.9 in November and 20.6 in December.
  Fact 0.16: The average number of snowy days at The South Pole is 203.0 for the year.
  Fact 0.17: The mean monthly sunshine hours at The South Pole are 406.1 in January, 497.2 in February, 195.3 in March, 0.0 in April, 0.0 in May, 0.0 in June, 0.0 in July, 0.0 in August, 34.1 in September, 390.6 in October, 558.0 in November and 616.9 in December.
  Fact 0.18: The mean monthly sunshine hours at The South Pole total 2,698.2 for the year.
  Fact 0.19: The mean daily sunshine hours at The South Pole are 13.1 in January, 17.6 in February, 6.3 in March, 0.0 in April, 0.0 in May, 0.0 in June, 0.0 in July, 0.0 in August, 1.1 in September, 12.6 in October, 18.6 in November and 19.9 in December.
  Fact 0.20: The mean daily sunshine hours at The South Pole are 7.4 for the year.
  Fact 0.21: Source 1 for the data is Pogoda.ru.net, for temperatures from 1981 to 2010 and extremes from 1957 to present.
  Fact 0.22: Source 2 for the data is Deutscher Wetterdienst, for precipitation from 1957 to 1988 and sun from 1978 to 1993.
  Fact 0.23: Source 2 also includes NOAA, for snowy days data from 1961 to 1988.

Retrieved items:
<item 1>
South Pole
More recent buildings are raised on stilts so that the snow does not build up against the sides of them . ( hide ) Climate data for The South Pole Month Jan Feb
Mar Apr May Jun Jul Aug Sep Oct Nov Dec Year Record high ° C ( ° F ) − 14.4 ( 6.1 ) − 20.6 ( − 5.1 ) − 26.7 ( − 16.1 ) − 27.8 ( − 18 ) − 25.1 ( − 13.2 ) − 28.8
( − 19.8 ) − 33.9 ( − 29 ) − 32.8 ( − 27 ) − 29.3 ( − 20.7 ) − 25.1 ( − 13.2 ) − 18.9 ( − 2 ) − 12.3 ( 9.9 ) − 12.3 ( 9.9 ) Average high ° C ( ° F ) − 26.0 ( −
14.8 ) − 37.9 ( − 36.2 ) − 49.6 ( − 57.3 ) − 53.
</item 1>

<item 2>
South Pole
This is because the US flies its resupply missions ( `` Operation Deep Freeze '' ) out of McMurdo Station , which is supplied from Christchurch , New Zealand .
Flora and fauna ( edit ) Due to its exceptionally harsh climate , there are no native resident plants or animals at the South Pole . Remarkably , though , off -
course south polar skuas and snow petrels are occasionally seen there . In 2000 it was reported that microbes had been detected living in the South Pole ice .
See also ( edit ) Antarctica portal List of Antarctic expeditions North Pole South Pole Telescope References ( edit ) Jump up ^ `` Moving the South Pole ''
Archived 2011 - 07 - 16 at the Wayback Machine. , NASA Quest ^ Jump up to : Amundsen -- Scott South Pole Station , National Science Foundation , Office of Polar
Programs Jump up ^ `` Where is the real Pole really ? '' . Retrieved 2008 - 03 - 25 . ^ Jump up to : `` Marker makes annual move '' , page 6 , Antarctic Sun .
January 8 , 2006 ; McMurdo Station , Antarctica .
</item 2>

<item 3>
South Pole
0 0.0 1.1 12.6 18.6 19.9 7.4 Source # 1 : Pogoda.ru.net ( temperatures , 1981 -- 2010 , extremes 1957 -- present ) Source # 2 : Deutscher Wetterdienst (
precipitation 1957 -- 1988 and sun 1978 -- 1993 ) , NOAA ( snowy days data , 1961 -- 1988 ) Time ( edit ) In most places on Earth , local time is determined by
longitude , such that the time of day is more - or-less synchronised to the position of the sun in the sky ( for example , at midday the sun is roughly at its
highest ) . This line of reasoning fails at the South Pole , where the sun rises and sets only once per year , and all lines of longitude , and hence all time
zones , converge . There is no a priori reason for placing the South Pole in any particular time zone , but as a matter of practical convenience the Amundsen --
Scott South Pole Station keeps New Zealand Time ( UTC + 12 ) .
</item 3>

<item 4>
South Pole
However , it is always low in the sky , reaching a maximum of 23.5 ° in December . Much of the sunlight that does reach the surface is reflected by the white
snow . This lack of warmth from the sun , combined with the high altitude ( about 2,800 metres ( 9,200 ft ) ) , means that the South Pole has one of the coldest
climates on Earth ( though it is not quite the coldest ; that record goes to the region in the vicinity of the Vostok Station , also in Antarctica , which lies
at a higher elevation ) . Temperatures at the South Pole are much lower than at the North Pole , primarily because the South Pole is located at altitude in the
middle of a continental land mass , while the North Pole is at sea level in the middle of an ocean , which acts as a reservoir of heat . The South Pole is at an
altitude of 9,300 feet ( 2,800 m ) but feels like 11,000 feet ( 3,400 m ). . Centrifugal force from the spin of the planet pulls the atmosphere toward the
equator .
</item 4>

<item 5>
North Pole
7 ( − 3.7 ) Record low ° C ( ° F ) − 47 ( − 53 ) − 50 ( − 58 ) − 50 ( − 58 ) − 41 ( − 42 ) − 24 ( − 11 ) − 12 ( 10 ) − 2 ( 28 ) − 12 ( 10 ) − 31 ( − 24 ) − 41 (
− 42 ) − 41 ( − 42 ) − 47 ( − 53 ) − 50 ( − 58 ) Average relative humidity ( % ) 83.5 83.0 83.0 85.0 87.5 90.0 90.0 89.5 88.0 84.5 83.0 83.0 85.83 Source :
Weatherbase Flora and fauna ( edit ) Polar bears are believed rarely to travel beyond about 82 ° North owing to the scarcity of food , though tracks have been
seen in the vicinity of the North Pole , and a 2006 expedition reported sighting a polar bear just 1 mi ( 1.6 km ) from the Pole .
</item 5>

<item 6>
South Pole
Centrifugal force from the spin of the planet pulls the atmosphere toward the equator . The South Pole is colder than the North Pole because of the elevation
difference . The North Pole is a few feet from sea level . In midsummer , as the sun reaches its maximum elevation of about 23.5 degrees , high temperatures at
the South Pole in January average at − 25.9 ° C ( − 15 ° F ) . As the six - month `` day '' wears on and the sun gets lower , temperatures drop as well : they
reach − 45 ° C ( − 49 ° F ) around sunset ( late March ) and sunrise ( late September ) . In midwinter , the average temperature remains steady at around − 58 °
C ( − 72 ° F ) .
</item 6>

<item 7>
South Pole
5 ) − 59.1 ( − 74.4 ) − 51.6 ( − 60.9 ) − 38.2 ( − 36.8 ) − 28.0 ( − 18.4 ) − 49.5 ( − 57.1 ) Average low ° C ( ° F ) − 29.6 ( − 21.3 ) − 43.1 ( − 45.6 ) − 56.8
( − 70.2 ) − 60.9 ( − 77.6 ) − 61.5 ( − 78.7 ) − 62.8 ( − 81 ) − 63.4 ( − 82.1 ) − 63.2 ( − 81.8 ) − 61.7 ( − 79.1 ) − 54.3 ( − 65.7 ) − 40.1 ( − 40.2 ) − 29.1
( − 20.4 ) − 52.2 ( − 62 ) Record low ° C ( ° F ) − 41.1 ( − 42 ) − 58.
</item 7>

<item 8>
South Pole
January 8 , 2006 ; McMurdo Station , Antarctica . Jump up ^ `` Sign at the ( ever moving ) actual geographical South Pole ( a few feet away from the Ceremonial
Pole ) '' . Pierre R. Schwob Physics / Astronomy . Retrieved 2013 - 05 - 25 . Jump up ^ Kiefer , Alex ( January 1994 ) . `` South Pole Marker '' . Retrieved
2008 - 03 - 24 . Jump up ^ `` List of Historic Sites and Monuments approved by the ATCM ( 2012 ) '' ( PDF ) . Antarctic Treaty Secretariat. 2012 . Retrieved
2014 - 01 - 07 . Jump up ^ ( 1 ) Polar Record / Volume 47 / Issue 03 / July 2011 Jump up ^ `` List of Historic Sites and Monuments approved by the ATCM ( 2012 )
'' ( PDF ) . Antarctic Treaty Secretariat. 2012 . Retrieved 2013 - 10 - 04 . Jump up ^ Armstrong , Terence ( 1971 ) .
</item 8>

<item 9>
North Pole
There is no permanent human presence at the North Pole and no particular time zone has been assigned . Polar expeditions may use any time zone that is
convenient , such as Greenwich Mean Time , or the time zone of the country from which they departed . Climate ( edit ) Arctic ice shrinkages of 2007 compared to
2005 and also compared to the 1979 -- 2000 average . Main article : Climate of the Arctic See also : Climate change in the Arctic The North Pole is
substantially warmer than the South Pole because it lies at sea level in the middle of an ocean ( which acts as a reservoir of heat ) , rather than at altitude
on a continental land mass . Despite being an ice cap , it shares some characteristics with a tundra climate ( ETf ) due to the July and August temperatures
peaking just above freezing . Winter temperatures at the North Pole can range from about − 50 to − 13 ° C ( − 58 to 9 ° F ) , averaging around − 31 ° C ( − 24 °
F ) .
</item 9>

<item 10>
South Pole
The Geographic South Pole is distinct from the South Magnetic Pole , the position of which is defined based on the Earth 's magnetic field . The South Pole is
at the center of the Southern Hemisphere . Contents ( hide ) 1 Geography 1.1 Ceremonial South Pole 1.2 Historic monuments 2 Exploration 2.1 Pre-1900 2.2 1900 --
1950 2.3 1950 -- present 3 Climate and day and night 4 Time 5 Flora and fauna 6 See also 7 References 8 External links Geography ( edit ) The Ceremonial South
Pole in 1998 . The Ceremonial South Pole as of February 2008 . For most purposes , the Geographic South Pole is defined as the southern point of the two points
where the Earth 's axis of rotation intersects its surface ( the other being the Geographic North Pole ) . However , the Earth 's axis of rotation is actually
subject to very small `` wobbles '' ( polar motion ) , so this definition is not adequate for very precise work .
</item 10>

<item 11>
South Pole
2 ) − 49.6 ( − 57.3 ) − 53.0 ( − 63.4 ) − 53.6 ( − 64.5 ) − 54.5 ( − 66.1 ) − 55.2 ( − 67.4 ) − 54.9 ( − 66.8 ) − 54.4 ( − 65.9 ) − 48.4 ( − 55.1 ) − 36.2 ( −
33.2 ) − 26.3 ( − 15.3 ) − 45.8 ( − 50.4 ) Daily mean ° C ( ° F ) − 28.4 ( − 19.1 ) − 40.9 ( − 41.6 ) − 53.7 ( − 64.7 ) − 57.8 ( − 72 ) − 58.0 ( − 72.4 ) − 58.9
( − 74 ) − 59.8 ( − 75.6 ) − 59.7 ( − 75.5 ) − 59.1 ( − 74.4 ) − 51.
</item 11>

<item 12>
South Pole
The geographic coordinates of the South Pole are usually given simply as 90 ° S , since its longitude is geometrically undefined and irrelevant . When a
longitude is desired , it may be given as 0 ° . At the South Pole , all directions face north . For this reason , directions at the Pole are given relative to
`` grid north '' , which points northwards along the prime meridian . Along tight latitude circles , clockwise is east , and counterclockwise is west , opposite
to the North Pole . The Geographic South Pole is located on the continent of Antarctica ( although this has not been the case for all of Earth 's history
because of continental drift ) . It sits atop a featureless , barren , windswept and icy plateau at an altitude of 2,835 metres ( 9,301 ft ) above sea level ,
and is located about 1,300 km ( 800 mi ) from the nearest open sea at Bay of Whales . The ice is estimated to be about 2,700 metres ( 9,000 ft ) thick at the
Pole , so the land surface under the ice sheet is actually near sea level .
</item 12>

<item 13>
South Pole
Deutscher Wetterdienst . Retrieved 5 April 2017 . Jump up ^ `` Amundsen -- Scott Climate Normals 1961 − 1990 '' . National Oceanic and Atmospheric
Administration . Retrieved 5 April 2017 . Jump up ^ Mark Sabbatini , `` Non-human life form seen at Pole '' , The Antarctic Sun , 5 January 2003 . Jump up ^ ``
Snow microbes found at South Pole '' , BBC News , 10 July 2000 External links ( edit ) Wikimedia Commons has media related to South Pole . Wikivoyage has a
travel guide for South Pole . NOAA South Pole Webcam 360 ° Panoramas of the South Pole Images of this location are available at the Degree Confluence Project
South Pole Photo Gallery Poles by the Australian Antarctic Division The Antarctic Sun -- Online news source for the U.S. Antarctic Program Big Dead Place UK
team makes polar trek history -- BBC News article on first expedition to Pole of Inaccessibility without mechanical assistance Listen to Ernest Shackleton
describing his 1908 South Pole Expedition , and read more about the recording on ( australianscreen online ) .
</item 13>

<item 14>
South Pole
004 ) 0.3 ( 0.012 ) 2.3 ( 0.091 ) Average precipitation days ( ≥ 0.1 mm ) 0.2 0.3 0.2 0.0 0.2 0.1 0.0 0.0 0.1 0.1 0.1 0.3 1.6 Average snowy days 22.0 19.6 13.6
11.4 17.2 17.3 18.2 17.5 11.7 16.7 16.9 20.6 203.0 Mean monthly sunshine hours 406.1 497.2 195.3 0.0 0.0 0.0 0.0 0.0 34.1 390.6 558.0 616.9 2,698.2 Mean daily
sunshine hours 13.1 17.6 6.3 0.0 0.0 0.0 0.0 0.0 1.1 12.6 18.6 19.
</item 14>

<item 15>
North Pole
However , a freak storm caused the temperature to reach 0.7 ° C ( 33 ° F ) for a time at a World Meteorological Organization buoy , located at 87.45 ° N , on
December 30 , 2015 . It was estimated that the temperature at the North Pole was between 30 and 35 ° F ( − 1 and 2 ° C ) during the storm . Summer temperatures
( June , July , and August ) average around the freezing point ( 0 ° C ( 32 ° F ) ) . The highest temperature yet recorded is 13 ° C ( 55 ° F ) , much warmer
than the South Pole 's record high of only − 12.3 ° C ( 9.9 ° F ) . A similar spike in temperatures occurred on November 15 , 2016 when temperatures hit
freezing . Yet again , February of 2018 featured a storm so powerful that temperatures at Cape Morris Jesup , the world northermost weather station in Greenland
, reached 6.1 ° C ( 43 ° F ) and spent 24 straight hours above freezing .
</item 15>

<item 16>
South Pole
South Pole - wikipedia South Pole Jump to : navigation , search This article is about the Geographic South Pole . For other uses , see South Pole (
disambiguation ) . Coordinates : 90 ° S 180 ° E ﻿ / ﻿ 90 ° S 180 ° E ﻿ / - 90 ; 180 The Geographic South Pole . ( The flag used on the flagpole is
interchangeable . ) Image taken by NASA showing Antarctica and the South Pole in 2005 . South Geographic Pole South Magnetic Pole ( 2007 ) South Geomagnetic
Pole ( 2005 ) South Pole of Inaccessibility The South Pole , also known as the Geographic South Pole or Terrestrial South Pole , is one of the two points where
the Earth 's axis of rotation intersects its surface . It is the southernmost point on the surface of the Earth and lies on the opposite side of the Earth from
the North Pole . Situated on the continent of Antarctica , it is the site of the United States Amundsen -- Scott South Pole Station , which was established in
1956 and has been permanently staffed since that year .
</item 16>

<item 17>
South Pole
The highest temperature ever recorded at the Amundsen -- Scott South Pole Station was − 12.3 ° C ( 9.9 ° F ) on Christmas Day , 2011 , and the lowest was − 82.8
° C ( − 117.0 ° F ) on June 23 , 1982 ( for comparison , the lowest temperature directly recorded anywhere on earth was − 89.2 ° C ( − 128.6 ° F ) at Vostok
Station on July 21 , 1983 , though − 93.2 ° C ( − 135.8 ° F ) was measured indirectly by satellite in East Antarctica between Dome A and Dome F in August 2010 )
. The South Pole has a desert climate , receiving very little precipitation . Air humidity is near zero . However , high winds can cause the blowing of snowfall
, and the accumulation of snow amounts to about 20 cm ( 8 in ) per year . The former dome seen in pictures of the Amundsen -- Scott station is partially buried
due to snow storms , and the entrance to the dome had to be regularly bulldozed to uncover it .
</item 17>

<item 18>
South Pole
1 ( − 42 ) − 58.9 ( − 74 ) − 71.1 ( − 96 ) − 75.0 ( − 103 ) − 78.3 ( − 108.9 ) − 82.8 ( − 117 ) − 80.6 ( − 113.1 ) − 79.3 ( − 110.7 ) − 79.4 ( − 110.9 ) − 72.0
( − 97.6 ) − 55.0 ( − 67 ) − 41.1 ( − 42 ) − 82.8 ( − 117 ) Average precipitation mm ( inches ) 0.3 ( 0.012 ) 0.6 ( 0.024 ) 0.2 ( 0.008 ) 0.1 ( 0.004 ) 0.2 (
0.008 ) 0.1 ( 0.004 ) Trace Trace 0.1 ( 0.004 ) 0.1 ( 0.004 ) 0.1 ( 0.004 ) 0.3 ( 0.012 ) 2.3 ( 0.
</item 18>

<item 19>
South Pole
Retrieved 2013 - 05 - 25 . Jump up ^ `` Crossing the Ice '' . Retrieved 2013 - 05 - 25 . Jump up ^ `` Wilson , nå er vi framme ! '' . Retrieved 2013 - 05 - 25 .
Jump up ^ Science question of the week , Goddard Space Flight Center . Jump up ^ `` The USAP Portal : Science and Support in Antarctica - Course Material '' .
www.usap.gov . Jump up ^ `` Why is the South Pole colder than the North Pole ? '' . Jump up ^ Matthew A. Lazzara ( 2011 - 12 - 28 ) . `` Preliminary Report :
Record Temperatures at South Pole ( and nearby AWS sites ... ) '' . Retrieved 2011 - 12 - 28 . Jump up ^ Your stay at Amundsen -- Scott South Pole Station
Archived 2006 - 02 - 02 at the Wayback Machine. , National Science Foundation Office of Polar Programs Jump up ^ `` How cold is the Antarctic ? '' . NIWA .
</item 19>

<item 20>
South Pole
The polar ice sheet is moving at a rate of roughly 10 metres per year in a direction between 37 ° and 40 ° west of grid north , down towards the Weddell Sea .
Therefore , the position of the station and other artificial features relative to the geographic pole gradually shift over time . The Geographic South Pole is
marked by a stake in the ice alongside a small sign ; these are repositioned each year in a ceremony on New Year 's Day to compensate for the movement of the
ice . The sign records the respective dates that Roald Amundsen and Robert F. Scott reached the Pole , followed by a short quotation from each man , and gives
the elevation as `` 9,301 FT . '' . A new marker stake is designed and fabricated each year by staff at the site . Ceremonial South Pole ( edit ) The Ceremonial
South Pole is an area set aside for photo opportunities at the South Pole Station . It is located some meters from the Geographic South Pole , and consists of a
metallic sphere on a short bamboo pole , surrounded by the flags of the original Antarctic Treaty signatory states .
</item 20>
=== END ITEM id=2f2c2edfae5d1028 ===

=== ITEM id=0ff65f84339efb6b ===
Gold sentences and facts:
Sentence 0: Character Actor Job House Song ( s ) Miss Hoolie Julie Wilson Nimmo Nursery teacher Green house Nursery Song : Everybody everyone Day off song : What do you want to do today ( Series 1 -- 2 ) Strike up the band ( Series 3 -- 4 ) Archie the Inventor Miles Jupp Inventor Pink castle I 'm Archie the Inventor ( Series 1 - 4 ) Great Inventions , Groovy Solutions ( Series 3 -- 4 ) Josie Jump Buki Akib ( series 1 - 2 ) Kasia Haddad ( Series 3 -- 4 ) Fitness instructor Yellow house Josie Jump is My Name ( Jump a Little Higher ) ( Series 1 - 4 ) Cheer You Up ( Series 3 -- 4 ) Edie McCredie Juliet Cadzow Bus driver Blue garage / house When I Honk My Horn ( Series 1 - 4 ) Let Me Take You on a Journey ( Series 3 -- 4 ) PC Plum Andrew Agnew Policeman Black and white police station I 'm PC Plum ( Series 1 -- 4 ) Follow the Clue ( Series 3 -- 4 ) Spencer the Painter Rodd Christensen Painter / Musician Orange house Climbing Up My Musical Ladder ( Series 1 -- 4 ) If You Need a Little Rhythm ( Series 3 -- 4 ) Suzie Sweet Mary Riggans Shop and café workers Red shop I 'm Suzie Sweet , I 'm Penny Pocket ( Series 1 -- 4 ) Suzie 's Cooking ( Series 3 -- 4 ) Penny Pocket Kim Tserkezie I 'm Suzie Sweet , I 'm Penny Pocket ( Series 1 -- 4 ) Sort It ( Series 3 -- 4 )
  Fact 0.0: Miss Hoolie is played by Julie Wilson Nimmo.
  Fact 0.1: Miss Hoolie's job is nursery teacher.
  Fact 0.2: Miss Hoolie's house is the Green house (Nursery).
  Fact 0.3: Miss Hoolie's Nursery Song is Everybody everyone.
  Fact 0.4: Miss Hoolie's Day off song is What do you want to do today (Series 1-2).
  Fact 0.5: Miss Hoolie's Day off song is Strike up the band (Series 3-4).
  Fact 0.6: Archie the Inventor is played by Miles Jupp.
  Fact 0.7: Archie the Inventor's job is inventor.
  Fact 0.8: Archie the Inventor's house is the Pink castle.
  Fact 0.9: Archie the Inventor's song is I'm Archie the Inventor (Series 1-4).
  Fact 0.10: Archie the Inventor's song is Great Inventions, Groovy Solutions (Series 3-4).
  Fact 0.11: Josie Jump is played by Buki Akib in Series 1-2.
  Fact 0.12: Josie Jump is played by Kasia Haddad in Series 3-4.
  Fact 0.13: Josie Jump's job is fitness instructor.
  Fact 0.14: Josie Jump's house is the Yellow house.
  Fact 0.15: Josie Jump's song is Josie Jump is My Name (Jump a Little Higher) (Series 1-4).
  Fact 0.16: Josie Jump's song is Cheer You Up (Series 3-4).
  Fact 0.17: Edie McCredie is played by Juliet Cadzow.
  Fact 0.18: Edie McCredie's job is bus driver.
  Fact 0.19: Edie McCredie's house is the Blue garage / house.
  Fact 0.20: Edie McCredie's song is When I Honk My Horn (Series 1-4).
  Fact 0.21: Edie McCredie's song is Let Me Take You on a Journey (Series 3-4).
  Fact 0.22: PC Plum is played by Andrew Agnew.
  Fact 0.23: PC Plum's job is policeman.
  Fact 0.24: PC Plum's house is the Black and white police station.
  Fact 0.25: PC Plum's song is I'm PC Plum (Series 1-4).
  Fact 0.26: PC Plum's song is Follow the Clue (Series 3-4).
  Fact 0.27: Spencer the Painter is played by Rodd Christensen.
  Fact 0.28: Spencer the Painter's job is painter and musician.
  Fact 0.29: Spencer the Painter's house is the Orange house.
  Fact 0.30: Spencer the Painter's song is Climbing Up My Musical Ladder (Series 1-4).
  Fact 0.31: Spencer the Painter's song is If You Need a Little Rhythm (Series 3-4).
  Fact 0.32: Suzie Sweet is played by Mary Riggans.
  Fact 0.33: Suzie Sweet's job is shop and café worker.
  Fact 0.34: Suzie Sweet's house is the Red shop.
  Fact 0.35: Suzie Sweet's song is I'm Suzie Sweet, I'm Penny Pocket (Series 1-4).
  Fact 0.36: Suzie Sweet's song is Suzie's Cooking (Series 3-4).
  Fact 0.37: Penny Pocket is played by Kim Tserkezie.
  Fact 0.38: Penny Pocket's song is I'm Suzie Sweet, I'm Penny Pocket (Series 1-4).
  Fact 0.39: Penny Pocket's song is Sort It (Series 3-4).

Retrieved items:
<item 1>
Balamory
The storyline revolves around simple problems designed to challenge pre schoolers ' minds . Songs ( edit ) There are many songs in Balamory , mainly sung by the
actors . These songs are used consistently throughout the series , when corresponding characters or circumstances are introduced . In the run starting from
September 2004 , new songs were introduced . These songs are longer and take up more time in the episode , so the old versions were still often used . In
addition to the character specific songs mentioned in the `` Characters '' section , there are two general songs : `` What 's the Story in Balamory ? '' is the
show 's theme song , sung over the opening titles and played as an instrumental over the closing credits . `` Which Coloured House Are We Going To ? '' is sung
by the main character of each episode after introducing that episode 's problem . Production ( edit ) Very few episodes feature actors other than the main
characters and the nursery children . Terry Wogan made a guest appearance in one episode ( The Game Show ) as a television director .
</item 1>

<item 2>
Balamory
Penny Pocket is a young woman who uses a wheelchair ; she has a talent for mathematics . Episodes ( edit ) A typical episode follows this general plan : The
opening credits show the town of `` Balamory '' with its brightly coloured houses . Miss Hoolie opens the nursery school , greets the nursery children , and
talks about that day 's weather . One of the other characters ( who will be the main character of that episode ) tells Miss Hoolie about a problem . This
character then sings `` Which Coloured House Are We Going To ? '' , asking the young viewers to guess which of the Balamory characters will be most helpful in
solving the problem . The main character then proceeds to visit several other characters until the problem is solved . Miss Hoolie and the main character
provide a summary of the story at each point , and a final recap at the end of the episode . For example , in one episode Josie Jump has been asked to look
after a neighbour 's rabbit , but does not know what it needs . She is advised to visit PC Plum , who advises her to feed it vegetables .
</item 2>

<item 3>
Balamory
It was also shown on TLC . In Ireland , episodes were shown until recently on weekdays on RTÉ Two 's The Den and continue to be shown on The Den 's replacement
, RTÉjr . Tobermory , Mull , the setting for the fictional town of Balamory Edie McCredie 's bus ( LDV Convoy ) in the Glasgow Museum of Transport Contents (
hide ) 1 Characters 2 Episodes 2.1 Episode guide 3 Audience 4 Songs 5 Production 6 Retirement 7 Awards 8 References 9 External links Characters ( edit ) There
are eight central characters in Balamory . Each character wears a distinctive colour of clothing like pink or yellow , and lives in a house of the same colour
like Archie lives in a pink castle , with the exception of Penny Pocket ( who shares the red house / shop with Suzie Sweet , and wears blue ) and PC Plum ( who
lives in the white house but wears a police uniform ) . Each character also has one or more individual songs .
</item 3>

<item 4>
Balamory
28 -- 30 minutes . Specials Production company ( s ) BBC Scotland Distributor BBC Release Original network CBeebies Picture format 16 : 9 Widescreen Audio
format Stereo Original release 10 February 2002 -- 14 April 2005 External links Website www.bbc.co.uk/cbeebies/shows/balamory Balamory is a Scottish live action
television series on British television ( BBC One , BBC Two and CBeebies ) for pre school children , about a fictional small island community called Balamory in
Scotland . It was produced between 10 February 2002 and 14 April 2005 by BBC Scotland , with 254 episodes made ( including a DVD exclusive Christmas episode ) .
The series was created by Brian Jameson . Balamory was filmed mostly in Tobermory on the Isle of Mull , with the exception of scenes at Archie 's castle filmed
at Fenton Tower in North Berwick , and other scenes , such as Camden and the nursery filmed in Glasgow . A select series of episodes was shown for two brief
seasons in the United States on the Discovery Kids channel . It was also shown on TLC .
</item 4>

<item 5>
Balamory
External links ( edit ) http://www.bbc.co.uk/cbeebies/shows/balamory Press release at the launch of Balamory ) at bbc.co.uk
http://www.bbc.co.uk/pressoffice/pressreleases/stories/2002/08_august/30/balamory.shtml CBeebies - Balamory ) at bbc.co.uk Balamory on IMDb Balamory at TV.com
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Balamory&oldid=807129679 '' Categories : Balamory BBC children 's television programmes Fictional
populated places in Scotland 2002 British television programme debuts 2005 British television programme endings 2000s Scottish television series Musical
television series Preschool education television series Television shows set in Scotland Isle of Mull 2002 establishments in Scotland BBC Scotland television
programmes 2000s British children 's television series Hidden categories : Use dmy dates from March 2014 Articles needing additional references from December
2010 All articles needing additional references Talk Contents About Wikipedia Dansk Polski Edit links This page was last edited on 26 October 2017 , at 02 : 40
.
</item 5>

<item 6>
Balamory
Balamory - wikipedia Balamory Jump to : navigation , search This article needs additional citations for verification . Please help improve this article by
adding citations to reliable sources . Unsourced material may be challenged and removed . ( December 2010 ) ( Learn how and when to remove this template message
) Balamory Created by Brian Jameson Starring Julie Wilson Nimmo Miles Jupp Kasia Haddad Buki Akib Juliet Cadzow Andrew Agnew Rodd Christensen Mary Riggans Kim
Tserkezie Country of origin United Kingdom Original language ( s ) English No. of episodes 254 , including Christmas special . Production Producer ( s ) Brian
Jameson Running time 19 -- 21 minutes . 28 -- 30 minutes .
</item 6>

<item 7>
Balamory
Edie McCredie drives the nursery school bus . She has travelled all over the world , and has a variety of photographs and souvenirs to talk about . She is also
an expert driver and motor mechanic , and occasionally gets exasperated with other road users . Police officer PC Plum aspires to be a master detective , but
Balamory is a crime free village . He spends most of his time watching wildlife and using his detective skills , to figure out what the animals have been doing
. He is also particularly interested in rules , regulations , and safety . Spencer is officially responsible for painting the coloured houses of Balamory , but
also paints pictures and creates music . His painter 's ladder is musical , each rung sounding a different note . Spencer is also the only American to reside in
Balamory and he is black . Suzie Sweet and Penny Pocket together run the village shop and cafe . Suzie Sweet is an older , grandmotherly figure who loves to
tell customers about the items in the shop . Penny Pocket is a young woman who uses a wheelchair ; she has a talent for mathematics .
</item 7>

<item 8>
Balamory
Each character also has one or more individual songs . Character Actor Job House Song ( s ) Miss Hoolie Julie Wilson Nimmo Nursery teacher Green house Nursery
Song : Everybody everyone Day off song : What do you want to do today ( Series 1 -- 2 ) Strike up the band ( Series 3 -- 4 ) Archie the Inventor Miles Jupp
Inventor Pink castle I 'm Archie the Inventor ( Series 1 - 4 ) Great Inventions ,
</item 8>

<item 9>
Balamory
This episode also featured Greg Hemphill ( Julie Wilson Nimmo 's husband in real life ) and John Altman , who plays Nick Cotton in the BBC soap opera EastEnders
. Celebrity chef Keith Floyd appeared in Suzie Sweet 's song `` Suzie 's Cookin ' '' . Occasionally , the shots of children entering the nursery are cut down
for repeats for time reasons . Retirement ( edit ) On 30 April 2005 , the BBC announced that it would not order another season of the series , citing they
wanted to experiment and create more new programme ideas . In that year , all the cast ( except for two of them ) performed a farewell touring show called ``
Balamory Live : Strike up the Band '' , a follow up to the `` Balamory Live : What 's The Story '' tour from 2004 . By the time the programme was retired , many
of the cast were also keen to move on . Miles Jupp , who played Archie , stated that his role caused some problems when he was performing stand up on the
Edinburgh Fringe , due to parents assuming his show was child friendly , and bringing their children to see it .
</item 9>

<item 10>
Balamory
Groovy Solutions ( Series 3 -- 4 ) Josie Jump Buki Akib ( series 1 - 2 ) Kasia Haddad ( Series 3 -- 4 ) Fitness instructor Yellow house Josie Jump is My Name (
Jump a Little Higher ) ( Series 1 - 4 ) Cheer You Up ( Series 3 -- 4 ) Edie McCredie Juliet Cadzow Bus driver Blue garage / house When I Honk My Horn ( Series 1
- 4 ) Let Me Take You on a Journey ( Series 3 -- 4 ) PC Plum Andrew Agnew Policeman Black and white police station I 'm PC Plum ( Series 1 -- 4 ) Follow the
Clue ( Series 3 -- 4 ) Spencer the Painter Rodd Christensen Painter / Musician Orange house Climbing Up My Musical Ladder ( Series 1 -- 4 ) If You Need a Little
Rhythm ( Series 3 -- 4 ) Suzie Sweet Mary Riggans Shop and café workers Red shop I 'm Suzie Sweet ,
</item 10>
=== END ITEM id=0ff65f84339efb6b ===

=== ITEM id=a52ee6c957510e04 ===
Gold sentences and facts:
Sentence 0: In Moulmein , the narrator -- Orwell , writing in the first person -- is a police officer during a period of intense anti-European sentiment . Although his intellectual sympathies lie with the Burmese , his official role makes him a symbol of the oppressive imperial power . As such , he is subjected to constant baiting and jeering by the local people .
  Fact 0.0: In Moulmein, the narrator is a police officer.
  Fact 0.1: The narrator is Orwell.
  Fact 0.2: Orwell writes in the first person.
  Fact 0.3: The narrator is a police officer during a period of intense anti-European sentiment.
  Fact 0.4: The narrator's intellectual sympathies lie with the Burmese.
  Fact 0.5: The narrator's official role makes him a symbol of the oppressive imperial power.
  Fact 0.6: The narrator is subjected to constant baiting and jeering by the local people.
  Fact 0.7: The narrator is subjected to this baiting because of his role as a symbol of imperial power.
Sentence 1: The essay describes the experience of the English narrator , possibly Orwell himself , called upon to shoot an aggressive elephant while working as a police officer in Burma . Because the locals expect him to do the job , he does so against his better judgment , his anguish increased by the elephant 's slow and painful death . The story is regarded as a metaphor for British imperialism , and for Orwell 's view that `` when the white man turns tyrant it is his own freedom that he destroys . ''
  Fact 1.0: The essay describes the experience of the English narrator.
  Fact 1.1: The narrator is possibly Orwell himself.
  Fact 1.2: The narrator is called upon to shoot an aggressive elephant.
  Fact 1.3: The narrator is working as a police officer in Burma when he is called upon to shoot the elephant.
  Fact 1.4: The locals expect the narrator to shoot the elephant.
  Fact 1.5: The narrator shoots the elephant against his better judgment.
  Fact 1.6: The narrator's anguish is increased by the elephant's slow and painful death.
  Fact 1.7: The story is regarded as a metaphor for British imperialism.
  Fact 1.8: The story is regarded as a metaphor for Orwell's view that when the white man turns tyrant it is his own freedom that he destroys.

Retrieved items:
<item 1>
The Deer Hunter
The film was about three steel workers in extraordinary circumstances . Apocalypse Now is surreal . The Deer Hunter is a parable ... Men who fight and lose an
unworthy war face some obvious and unpalatable choices . They can blame their leaders ... or they can blame themselves . Self - blame has been a great burden
for many war veterans . So how does a soldier come to terms with his defeat and yet still retain his self - respect ? One way is to present the conquering enemy
as so inhuman , and the battle between the good guys ( us ) and the bad guys ( them ) so uneven , as to render defeat irrelevant . Inhumanity was the theme of
The Deer Hunter 's portrayal of the North Vietnamese prison guards forcing American POWs to play Russian roulette . The audience 's sympathy with prisoners who
( quite understandably ) cracked thus completes the chain . Accordingly , some veterans who suffered in that war found the Russian roulette a valid allegory .
''
</item 1>

<item 2>
Shooting an Elephant
Retrieved 2011 - 10 - 08 . Jump up ^ `` Orwell still matters : Shooting an Elephant '' . rogalinski.com.pl -- Journalist blog . July 22 , 2011 . Archived from
the original on May 19 , 2012 . Retrieved 2011 - 10 - 02 . ^ Jump up to : `` Staloysius : Shooting an Elephant analysis '' . Archived from the original on 2012
- 04 - 06 . Retrieved 2011 - 10 - 08 . Jump up ^ `` Oppapers : Shooting an Elephant analysis '' . Retrieved 2011 - 10 - 10 . Jump up ^ `` Shooting an Elephant
'' . IMDb . September 9 , 2014 . Retrieved February 21 , 2015 . Further reading ( edit ) Shooting an Elephant `` Audio Version of Shooting an Elephant '' Audio
version of `` Shooting an Elephant '' read by Patrick E. McLean Orwell , George ( 1968 ) ( 1958 ) . Selected Writings . Heinemann Educational Books .
</item 2>

<item 3>
Shooting an Elephant
Fact or fiction ( edit ) The degree to which the story is fiction has been disputed . In his biography of Orwell , George Orwell : A Life , Bernard Crick cast
doubt on the idea that Orwell himself actually shot an elephant . No independent account of Orwell 's actions has been found and there was no official record of
the incident , which was unusual considering the destruction of valuable property . Peter Davison , the editor of Orwell 's Complete Works , includes an
interview with George Stuart , a contemporary of Orwell in Burma , who said that Orwell was transferred to Kathar as punishment for shooting an elephant . `` An
elephant was considered a valuable asset to any timber firm ... and Orwell would have been severely reprimanded for such unnecessary slaughter . It was not long
after the incident that he was transferred from Moulmein to a quiet post in Upper Burma called Katha . '' Davison also includes in the complete works a news
item from the Rangoon Gazette , March 22 , 1926 which describes a Major E.C. Kenny shooting an elephant in similar circumstances .
</item 3>

<item 4>
Shooting an Elephant
The essay finishes with him wondering if they will even understand his motive for having killed the elephant as he merely wished to salvage his pride .
Conscience ( edit ) The narrator 's conscience plagues him greatly as he finds himself trapped between the `` hatred of the empire ( he ) served '' and his ``
rage against the evil - spirited little beasts who tried to make ( his ) job impossible . '' He claims that he is `` all for the Burmese and all against the
British '' and goes on to say that `` feelings like these are the normal by - products of imperialism ; ask any Anglo - Indian official , if you can catch him
off duty . '' This creates a sense of empathy from the imperialists for the natives , but as they treat their conquerors badly , they start to feel less guilty
and so treat them badly once more . Film adaptation ( edit ) In 2015 , `` Shooting an Elephant '' was adapted into a short film by director Juan Pablo Rothie
and Academy Award nominated writer Alec Sokolow . The film was shot entirely on location in Nepal starring Barry Sloane as Eric Blair . Fact or fiction ( edit )
The degree to which the story is fiction has been disputed .
</item 4>

<item 5>
Shooting an Elephant
wikipedia.org/w/index.php?title=Shooting_an_Elephant&oldid=825385267 '' Categories : Essays by George Orwell 1936 essays Works originally published in British
magazines Works originally published in literary magazines Hidden categories : Pages using deprecated image syntax Talk Contents About Wikipedia Dansk Deutsch
Español Esperanto עברית Svenska 中文 Edit links This page was last edited on 13 February 2018 , at 02 : 41 . About Wikipedia
</item 5>

<item 6>
Shooting an Elephant
) `` Inside the Whale '' ( 1940 ) `` My Country Right or Left '' ( 1940 ) `` England Your England '' ( 1941 ) `` The Lion and the Unicorn : Socialism and the
English Genius '' ( 1941 ) `` The Art of Donald McGill '' ( 1940 ) `` Poetry and the Microphone '' ( 1943 ) `` Raffles and Miss Blandish '' ( 1944 ) `` Good Bad
Books '' ( 1945 ) `` Notes on Nationalism '' ( 1945 ) `` Books v. Cigarettes '' ( 1946 ) `` Confessions of a Book Reviewer '' ( 1946 ) `` Decline of the English
Murder '' ( 1946 ) `` A Good Word for the Vicar of Bray '' ( 1946 ) `` How the Poor Die '' ( 1946 ) `` The Moon Under Water '' ( 1946 ) `` A Nice Cup of Tea ''
( 1946 ) `` Pleasure Spots '' ( 1946 ) `` Politics and the English Language '' ( 1946 ) `` The Politics of Starvation '' ( 1946 ) `` Politics vs.
</item 6>

<item 7>
Shooting an Elephant
After Orwell 's death in 1950 , the essay was republished several times , including in Shooting an Elephant and Other Essays ( 1950 ) , Inside the Whale and
Other Essays ( 1957 ) , and Selected Writings ( 1958 ) . Contents ( hide ) 1 Context 2 Events 3 Themes 3.1 Imperialism 3.2 Conqueror and conquered 3.3
Conscience 4 Film adaptation 5 Fact or fiction 6 See also 7 References 8 Further reading Context ( edit ) Britain conquered Burma over a period of 62 years (
1823 -- 1886 ) , during which three Anglo - Burmese wars took place , and incorporated it into its Indian Empire . It was administered as a province of India
until 1937 , when it became a separate , self - governing colony , attaining its independence on January 4 , 1948 . With a strong interest in the lives of the
working class , Orwell -- born in India to a middle - class family , but brought up in Britain -- held the post of assistant superintendent in the British
Indian Imperial Police in Burma from 1922 to 1927 .
</item 7>

<item 8>
Shooting an Elephant
After inquiring as to the elephant 's behavior and delaying for some time , he shoots the elephant several times , wounding it but unable to kill it . The
narrator then leaves the beast , unable to be in its presence as it continues to suffer . He later learns that it was stripped , nearly to the bone , within
hours . His elderly colleagues agree that killing the elephant was the best thing to do , but the younger ones believe that it was worth more than the Indian it
killed . The narrator then wonders if they will ever understand that he did it `` solely to avoid looking a fool . '' Themes ( edit ) Imperialism ( edit ) An
anti-imperialist writer , Orwell promotes the idea that , through imperialism , both conqueror and conquered are destroyed . Orwell clearly states his
displeasure with colonial Britain : `` I had already made up my mind that imperialism was an evil thing ... I was all for the Burmese and all against their
oppressors , the British . '' The narrator perceives that the conqueror is not in control , but it is rather the will of the people that governs his actions .
</item 8>

<item 9>
Sing (2016 American film)
Shy teenage elephant Meena fails her audition out of stage fright , while Ash 's boyfriend Lance is dismissed from the contest . Rosita is paired with another
contestant , an exuberant pig named Gunter , for a dance routine . Although Buster discovers the flyers show a prize of $100,000 ( money he does not have ) , he
remains optimistic . Buster convinces Eddie to arrange a visit with Eddie 's grandmother , former opera singer and theater actress Nana Noodleman , to persuade
her to sponsor the prize money . She is hesitant to contribute but agrees to see a private screening of the show . Encouraged by her grandfather , Meena tries
to ask Buster for another chance , but becomes his stage hand instead . When one of the acts quits , and another is injured , Meena is added as an act . The
performers ' individual problems begin to hinder rehearsals : Rosita flounders in her dance routine with Gunter , after having been distracted by her parenting
duties that have fallen into disarray .
</item 9>

<item 10>
Shooting an Elephant
Literature : An Examination of Gulliver 's Travels '' ( 1946 ) `` The Prevention of Literature '' ( 1946 ) `` Riding Down from Bangor '' ( 1946 ) `` Second
Thoughts on James Burnham '' ( 1946 ) `` Some Thoughts on the Common Toad '' ( 1946 ) `` Why I Write '' ( 1946 ) `` Lear , Tolstoy and the Fool '' ( 1947 ) ``
The English People '' ( 1947 ) `` Such , Such Were the Joys '' ( 1952 ) Collections `` As I Please '' ( 1943 -- 1947 ) `` London Letters '' ( 1941 -- 1946 )
Betrayal of the Left ( 1941 ) Inside the Whale and Other Essays ( 1940 ) Critical Essays ( 1946 ) Related Searchlight Books Secker and Warburg Victor Gollancz
Ltd Eileen O'Shaughnessy Sonia Orwell Orwell 's list ( 1949 ) Eric & Us Why Orwell Matters Orwell Award Orwell Prize Orwellian Retrieved from ``
https://en.wikipedia.org/w/index.
</item 10>

<item 11>
Shooting an Elephant
In Moulmein , the narrator -- Orwell , writing in the first person -- is a police officer during a period of intense anti-European sentiment . Although his
intellectual sympathies lie with the Burmese , his official role makes him a symbol of the oppressive imperial power . As such , he is subjected to constant
baiting and jeering by the local people . After receiving a call regarding a normally tame elephant 's rampage , the narrator , armed with a . 44 caliber
Winchester rifle and riding on a pony , goes to the town where the elephant has been seen . Entering one of the poorest quarters , he receives conflicting
reports and contemplates leaving , thinking the incident is a hoax . The narrator then sees a village woman chasing away children who are looking at the corpse
of an Indian whom the elephant has trampled and killed . He sends an order to bring an elephant rifle and , followed by a group of roughly a few thousand people
, heads toward the paddy field where the elephant has rested in its tracks . Although he does not want to kill the elephant now that it seems peaceful , the
narrator feels pressured by the demand of the crowd for the act to be carried out .
</item 11>

<item 12>
The Deer Hunter
Three decades later , ' imagination ' seems to have stilled those worries ... and The Deer Hunter is one of the great American films . '' In her review ,
Pauline Kael wrote , `` The Vietcong are treated in the standard inscrutable - evil Oriental style of the Japanese in the Second World War movies ... The
impression a viewer gets is that if we did some bad things there we did them ruthlessly but impersonally ; the Vietcong were cruel and sadistic . '' In his
Vanity Fair article `` The Vietnam Oscars '' , Peter Biskind wrote that the political agenda of The Deer Hunter was something of a mystery : `` It may have been
more a by - product of Hollywood myopia , the demands of the war - film genre , garden - variety American parochialism , and simple ignorance than it was the
pre-meditated right - wing road map it seemed to many . '' Cast and crew response ( edit ) According to Christopher Walken , the historical context was not
paramount : `` In the making of it , I do n't remember anyone ever mentioning Vietnam ! ''
</item 12>

<item 13>
Shooting an Elephant
As ruler , he notes that it is his duty to appear resolute , with his word being final . I perceived in this moment that when the white man turns tyrant it is
his own freedom that he destroys . He becomes a sort of hollow , posing dummy , the conventionalized figure of a sahib . For it is the condition of his rule
that he shall spend his life in trying to impress the `` natives , '' and so in every crisis he has got to do what the `` natives '' expect of him . He wears a
mask , and his face grows to fit it . I had got to shoot the elephant . I had committed myself to doing it when I sent for the rifle . A sahib has got to act
like a sahib ; he has got to appear resolute , to know his own mind and do definite things . To come all that way , rifle in hand , with two thousand people
marching at my heels , and then to trail feebly away , having done nothing -- no , that was impossible . The crowd would laugh at me . And my whole life , every
white man 's life in the East , was one long struggle not to be laughed at .
</item 13>

<item 14>
Shooting an Elephant
Shooting an elephant - wikipedia Shooting an elephant Jump to : navigation , search `` Shooting an Elephant '' Cover of first anthology publication Author
George Orwell Country United Kingdom Genre ( s ) Unknown whether fiction or non-fiction Published in New Writing Publication date 1936 `` Shooting an Elephant
'' is an essay by George Orwell , first published in the literary magazine New Writing in late 1936 and broadcast by the BBC Home Service on 12 October 1948 .
The essay describes the experience of the English narrator , possibly Orwell himself , called upon to shoot an aggressive elephant while working as a police
officer in Burma . Because the locals expect him to do the job , he does so against his better judgment , his anguish increased by the elephant 's slow and
painful death . The story is regarded as a metaphor for British imperialism , and for Orwell 's view that `` when the white man turns tyrant it is his own
freedom that he destroys . '' Orwell spent some of his life in Burma in a position akin to that of the narrator , but the degree to which his account is
autobiographical is disputed , with no conclusive evidence to prove it to be fact or fiction .
</item 14>

<item 15>
Shooting an Elephant
`` Moulmein used to be full of elephants ... '' ( employed to ) haul logs in the timber firms . `` Ordinary tamed elephants have been part of Burmese life for
centuries , ... the rare and revered white elephant , is believed in Buddhist legend to be a symbol of purity and power . '' By the time Orwell moved to
Moulmein , in 1926 , `` ... he was most probably ambivalent about the colonial state of which he was a part . The Kipling - inspired romance of the Raj had been
worn thin by the daily realities of his job in which , ... he witnessed ' the dirty work of Empire at close quarters ' . '' Orwell writes how he was trapped
between his own resentment towards the Empire and the Burmese people 's resentment towards him . As a member of the ruling power , he is cornered into doing
what the `` natives '' expect of him : `` He wears a mask , and his face grows to fit it . '' `` Events ( edit ) A passport photo of Orwell , taken during his
time in the Burmese police force .
</item 15>

<item 16>
Shooting an Elephant
Selected Writings . Heinemann Educational Books . ISBN 0 - 435 - 13675 - 5 . Orwell , George ( 1969 ) ( 1957 ) . Inside the Whale and other essays . ISBN 0 - 14
- 001185 - 4 . ( hide ) George Orwell Bibliography Novels Burmese Days ( 1934 ) A Clergyman 's Daughter ( 1935 ) Keep the Aspidistra Flying ( 1936 ) Coming Up
for Air ( 1939 ) Animal Farm ( 1945 ) Nineteen Eighty - Four ( 1949 ) Nonfiction Down and Out in Paris and London ( 1933 ) The Road to Wigan Pier ( 1937 )
Homage to Catalonia ( 1938 ) Essays `` A Hanging '' ( 1931 ) `` The Spike '' ( 1931 ) `` Bookshop Memories '' ( 1936 ) `` Shooting an Elephant '' ( 1936 ) ``
Spilling the Spanish Beans '' ( 1937 ) `` Boys ' Weeklies '' ( 1940 ) `` Inside the Whale '' ( 1940 ) `` My Country Right or Left '' (
</item 16>

<item 17>
Shooting an Elephant
Although it is not the narrator 's wish to shoot the elephant , and even though he holds a weapon far beyond the technological capabilities of the natives , his
will is not his own and , due to their expectation , he realises that he must shoot the elephant ; `` I was only an absurd puppet pushed to and fro by the will
of those yellow faces behind . '' Reflectively , the narrator realises that being forced to impose strict laws and to shoot the elephant -- he states his
feelings against the act , but submits after comprehending he `` had got to shoot the elephant '' -- illustrates an inherent problem of hegemony : `` when the
white man turns tyrant it is his own freedom that he destroys . '' By enforcing the strict British rule , he is forfeiting his freedom while concurrently
oppressing the Burmese . Conqueror and conquered ( edit ) The narrator 's situation throughout the essay is one of little prospect or prominence . He comments
on how , even though he is of the ruling class , he finds himself either largely ignored by the Burmese people or hated .
</item 17>

<item 18>
The Green Mile (novel)
Despite believing himself to be an `` Enlightenment '' man , he displays prejudice in his stance on `` Negroes '' and tries to convince Paul of John Coffey 's
guilt . Elaine Connelly -- A friend of Paul in the present - day nursing home where he tells his story . She is later revealed to be the grandmother of the
Speaker of the Georgia House of Representatives , using this position to scare Brad Dolan from harassing Paul . Homer Cribus -- The Sheriff of Trapingus County
, where the murders of the Detterick twins took place . Despite playing no part in apprehending John Coffey , he later shows up at the execution . An outspoken
Baptist with strong racial prejudice and immensely overweight , he later succumbs to a heart attack while having sex with a 17 - year - old African American in
his office . Rob McGee -- The Deputy Sheriff of Trapingus County , who led the search party which found John Coffey . While displaying strong doubt about Coffey
's guilt after being shown signs of innocence by Paul Edgecombe , he is still powerless to call for an appeal as he is subordinate to Sheriff Cribus , whom he
allegedly hopes to succeed .
</item 18>

<item 19>
Shooting an Elephant
Kenny shooting an elephant in similar circumstances . When one biographer questioned Orwell 's wife , Sonia Brownell , she replied , `` Of course he shot a
fucking a ( sic ) elephant . He said he did . Why do you always doubt his word ! '' See also ( edit ) Burmese Days Chunee George Orwell bibliography Musth Such
, Such Were the Joys References ( edit ) ^ Jump up to : Runciman , David . Political Hypocrisy : The Mask of Power , from Hobbes to Orwell and Beyond .
Princeton University Press , 2010 , pp. 182 -- 183 . ^ Jump up to : Orwell , George . `` Shooting an Elephant '' , The Literature Network , accessed April 17 ,
2011 . Jump up ^ George Orwell : A Life ^ Jump up to : Larkin , Emma ( 2005 ) . Finding George Orwell in Burma ( First American ed . ) . New York : The Penguin
Press . ISBN 1 - 59420 - 052 - 1 . Jump up ^ `` Elements of Fiction and Total Effect in Shooting an Elephant by George Orwell ( 2004 ) '' .
</item 19>

<item 20>
Shooting an Elephant
He remarks in the first sentence , `` I was hated by large numbers of people -- the only time in my life that I have been important enough for this to happen to
me . '' Only with the expectation of a killing do the locals find him `` momentarily worth watching . '' He describes how , as a police officer , he was often a
target for mockery from the locals , as was any European who provided an easy target . In contrast to his description of the natives as `` little beasts '' ,
the narrator labels the elephant as a `` great beast '' , suggesting he holds it in higher esteem than the locals . This is somewhat paradoxical , however , as
the narrator 's own job is demeaning and forces him to see `` the dirty work of the Empire at close quarters '' . The narrator singles out `` Buddhist priests
'' -- persons synonymous with peace and goodwill -- to be `` the worst of all '' and comments on how he would gladly `` drive a bayonet into a Buddhist priest
's guts '' . Having killed the elephant , the narrator considers how he was glad it killed the `` coolie '' as that gave him full legal backing .
</item 20>
=== END ITEM id=a52ee6c957510e04 ===

=== ITEM id=8f9f6aaa466ca7f5 ===
Gold sentences and facts:
Sentence 0:  The women's events are the Vans Hawaiian Pro at Haleiwa Ali'i Beach Park; the Roxy Pro at Sunset Beach; and the Billabong Pro Maui at Honolua Bay, Maui.
  Fact 0.0: The women's events include the Vans Hawaiian Pro at Haleiwa Ali'i Beach Park.
  Fact 0.1: The women's events include the Roxy Pro at Sunset Beach.
  Fact 0.2: The women's events include the Billabong Pro Maui at Honolua Bay, Maui.
Sentence 1: Haleʻ iwa is a North Shore community and census-designated place (CDP) in the Waialua District of the island of Oʻ ahu, City and County of Honolulu.
  Fact 1.0: Haleʻiwa is a North Shore community.
  Fact 1.1: Haleʻiwa is a census-designated place (CDP).
  Fact 1.2: Haleʻiwa is in the Waialua District of the island of Oʻahu.
  Fact 1.3: Haleʻiwa is in the City and County of Honolulu.

Retrieved items:
<item 1>
Offshore Festival
The Offshore Festival was a camp-out rock and alternative music festival held during Easter at a farm near Torquay, Victoria, Australia from the late 1990s to
2001.

 It was run by the same organisers as the Falls Festival, held at nearby Lorne on New Year's Eve.

 It interlinked with the Rip Curl Pro surfing event, held at nearby Bells Beach, and festival ticketholders had free admission to the surfing event.
</item 1>

<item 2>
World Match Racing Tour
The World Match Racing Tour is an annual match racing tour and World Championship in the match racing event of sailing.

 The World Match Racing Tour has "special event"-status from the International Sailing Federation.

 The Tour awards over US$1.5 million in prize money, with points awarded at each event culminating in the crowning of the ISAF Match Racing World Champion.

 A US$500,000 overall prize pool for the Championship is now on offer.
</item 2>

<item 3>
1999 Croatian Bol Ladies Open – Doubles
The 1999 Croatian Bol Ladies Open – Doubles was the doubles event of the sixth edition of the Croatian Bol Ladies Open, a WTA Tier IV tournament and the most
prestigious women's tennis tournament held in Croatia.

 Laura Montalvo and Paola Suárez were the defending champions, Montalvo having won the last three doubles competitions in Bol, but neither competed this year.
</item 3>

<item 4>
Women's football at the 2015 Pacific Games
The 2015 Pacific Games women's football tournament was the 4th edition of the Pacific Games women's football tournament.

 The women's football tournament was held in Port Moresby, Papua New Guinea between 6–16 July 2015 as part of the 2015 Pacific Games.

 The tournament was open to full women's national teams (unlike the men's tournament, which was age-restricted).
</item 4>

<item 5>
Sport Mundi Tournament
The Sport Mundi Tournament is a Spanish pre-season women's football invitational charitable tournament held every August in Irun since 2005.

 It is contested by four teams, usually including regional powerhouses Athletic Bilbao and Real Sociedad.

 Athletic is the most successful team in the competition with four titles, followed by Levante UD and Real Sociedad with two each.
</item 5>

<item 6>
2017 Apia International Sydney – Women's Doubles
Martina Hingis and Sania Mirza were the defending champions, but chose not to participate together this year.

 Hingis played alongside Coco Vandeweghe, but lost in the quarterfinals to Tímea Babos and Anastasia Pavlyuchenkova.

 Mirza teamed up with Barbora Strýcová, but lost in the final to Babos and Pavlyuchenkova, 4–6, 4–6.
</item 6>

<item 7>
2001–02 Volvo Ocean Race
The 2001–02 Volvo Ocean Race was the eighth edition of the around-the-world sailing event Volvo Ocean Race, and the first under the name Volvo Ocean Race.

 For the 2001–02 the sponsorship of the race was taken over by Volvo and Volvo Cars.

 The race was renamed the Volvo Ocean Race.

 Stopovers were added in Germany, France, and Sweden being the Volvo's three biggest car markets in Europe.

 In addition the points system had been modified significantly in an effort to keep the race competitive until the final leg.

 The previous "points" race having been effectively won two full legs before the final gun.
</item 7>

<item 8>
Triple Crown of Surfing
The Vans Triple Crown of Surfing is a Hawaiian specialty series of professional surfing events, offering three events to men and three events to women.

 For the men, those events are the Reef Hawaiian Pro at Haleiwa Ali'i Beach Park; the O'Neill World Cup of Surfing at Sunset Beach; and the Billabong Pipeline
Masters at the Banzai Pipeline.

 The women's events are the Vans Hawaiian Pro at Haleiwa Ali'i Beach Park; the Roxy Pro at Sunset Beach; and the Billabong Pro Maui at Honolua Bay, Maui.
</item 8>

<item 9>
Merrie Monarch Festival
The Merrie Monarch Festival is a week-long cultural festival that takes place annually in Hilo, Hawaii during the week after Easter.

 It honors King David Kalākaua, who was called the "Merrie Monarch" for his patronage of the arts and is credited with restoring many Hawaiian cultural
traditions during his reign, including the hula.

 Many "hālau hula" (schools), including some from the U.S. mainland and some international performers, attend the festival each year to participate in
exhibitions and competitions.

 The festival has received worldwide attention and is considered the most prestigious of all hula contests.
</item 9>

<item 10>
Graph query row:
series: Vans Triple Crown of Surfing
event: Vans Hawaiian Pro
held_on: None
location: Haleiwa Ali'i Beach Park
event_location: None
</item 10>

<item 11>
1988 Volvo International – Doubles
Jorge Lozano and Todd Witsken won in the final 6–3, 7–6 against Pieter Aldrich and Danie Visser.
</item 11>

<item 12>
Santa Barbara International Marathon
The Santa Barbara International Marathon and Half Marathon is an annual race that takes place in Goleta, California and Santa Barbara, California.

 The inaugural race was on December 6, 2009.

 For the last five years the Santa Barbara City College has been the official host for the finish line and general operations.

 Rusty and June Snow are the co-directors of the race with Dan Campbell as the technical director.

 The Snow's moved from the East Coast and wanted to bring a marathon to Santa Barbara.

 After a few years of getting the race approved and organized it was finally set to happen in 2009, Rusty Snow states, “I learned to be stubborn from running
marathons.”

 The Santa Barbara International Marathon course serves as a Boston Marathon qualifier.
</item 12>

<item 13>
Dana Brown
Dana Brown (born December 11, 1959 in Dana Point, California) is an American surfer and filmmaker, and is the oldest son of filmmaker Bruce Brown.

 His films include "The Endless Summer Revisited" (2000) which is made up of unused footage from "The Endless Summer" (1964) and "The Endless Summer II" (1994),
as well as some original interviews with the stars of those films.

 His first all-original film was "Step Into Liquid" (2003) followed by a documentary on the Baja 1000 titled "Dust to Glory" (2005).

 In 2009, he debuted a new film called "Highwater" during the 100th anniversary of the Santa Monica Pier; the film follows life on the North Shore and the
surfers who compete in the Vans Triple Crown of Surfing.

 In 2014, the movie "On Any Sunday, The Next Chapter" continues the saga of motocross documentaries which began with the 1972 Academy Award for Documentary
Feature nominated film "On Any Sunday" (1971).
</item 13>

<item 14>
1989 Volvo International – Doubles
Jorge Lozano and Todd Witsken were the defending champions but did not compete that year.
</item 14>

<item 15>
Ocean City Open
The Ocean City Open is a defunct tennis tournament that was played on the Grand Prix tennis circuit in 1977.

 The event was held in Ocean City, Maryland.

 Vitas Gerulaitis won the singles title while Alex Metreveli and Bill Scanlon partnered to win the doubles title.
</item 15>

<item 16>
2015 Apia International Sydney – Women's Doubles
Tímea Babos and Lucie Šafářová were the defending champions, but chose not to participate together.

 Babos played alongside Kristina Mladenovic, but lost in the semifinals to Raquel Kops-Jones and Abigail Spears.

 Šafářová teamed up with Belinda Bencic, but lost in the first round to Kimiko Date-Krumm and Karolína Plíšková.

<br>
</item 16>

<item 17>
1981 Pepsi Grand Slam
The 1981 Pepsi Grand Slam was a men's tennis tournament played on outdoor clay courts in Boca Raton, Florida, USA The event was part of the 1981 Volvo Grand
Prix circuit.

 It was the sixth edition of the tournament and was held from February 14 through February 15, 1981.

 Four–time winner and defending champion Björn Borg withdrew a day before the tournament began after coming down with the flu.

 He was replaced by Vitas Gerulaitis.

 John McEnroe won the singles title and $150,000 first prize money.
</item 17>

<item 18>
Andy Irons
Philip Andrew Irons (July 24, 1978November 2, 2010) was an American professional surfer.

 Irons learned to surf on the dangerous and shallow reefs of the North Shore in Kauai, Hawaii.

 Over the course of his professional career, he won three world titles (2002, 2003, 2004), three Quiksilver Pro France titles (2003, 2004, 2005), two Rip Curl
Pro Search titles (2006 and 2007) and 20 elite tour victories including the Vans Triple Crown of Surfing four times from 2002-2006.

 On September 3, 2010 he won the Billabong Pro Teahupoo in Tahiti.

 He and his family hosted the Annual Irons Brothers Pinetrees Classic, a contest for youngsters.

 The Governor of Hawaii declared February 13 forever "Andy Irons Day".

 He is the only surfer to have won a title at every venue on the ASP calendar.
</item 18>

<item 19>
Reef Hawaiian Pro
The Reef Hawaiian Pro is a surfing event held annually on the North Shore, Oahu, Hawaii.

 It is currently the first leg of the Triple Crown of Surfing.

 Surfers compete for a share of $135,000 (men) or $35,000 (women) prize money.

 Since it carries a 6-star rating, the event is critical for those who want to qualify for the ASP World Tour.
</item 19>

<item 20>
2012 Monterrey Open
The 2012 Monterrey Open was a women's tennis tournament played on outdoor hard courts.

 It was the 4th edition of the Monterrey Open and was an International tournament on the 2012 WTA Tour.

 It took place at the Sierra Madre Tennis Club in Monterrey, Mexico, from 20 to 26 February.

 Tímea Babos won the singles title.
</item 20>
=== END ITEM id=8f9f6aaa466ca7f5 ===
