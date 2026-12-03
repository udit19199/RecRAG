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

This file has 7 items.

=== ITEM id=f6ced792592f3dfe ===
Gold sentences and facts:
Sentence 0: At the University of Arizona, where records have been kept since 1894, the record maximum temperature was 115 °F (46 °C) on June 19, 1960, and July 28, 1995, and the record minimum temperature was 6 °F (−14 °C) on January 7, 1913. There are an average of 150.1 days annually with highs of 90 °F (32 °C) or higher and an average of 26.4 days with lows reaching or below the freezing mark. Average annual precipitation is 11.15 in (283 mm). There is an average of 49 days with measurable precipitation. The wettest year was 1905 with 24.17 in (614 mm) and the driest year was 1924 with 5.07 in (129 mm). The most precipitation in one month was 7.56 in (192 mm) in July 1984. The most precipitation in 24 hours was 4.16 in (106 mm) on October 1, 1983. Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898 and March 1922.
  Fact 0.0: The University of Arizona has kept weather records since 1894.
  Fact 0.1: The record maximum temperature at the University of Arizona was 115 °F (46 °C), set on June 19, 1960, and on July 28, 1995.
  Fact 0.2: The record minimum temperature at the University of Arizona was 6 °F (−14 °C), set on January 7, 1913.
  Fact 0.3: The University of Arizona averages 150.1 days annually with highs of 90 °F (32 °C) or higher.
  Fact 0.4: The University of Arizona averages 26.4 days annually with lows reaching or below the freezing mark.
  Fact 0.5: Average annual precipitation at the University of Arizona is 11.15 in (283 mm).
  Fact 0.6: The University of Arizona averages 49 days with measurable precipitation.
  Fact 0.7: The wettest year at the University of Arizona was 1905, with 24.17 in (614 mm).
  Fact 0.8: The driest year at the University of Arizona was 1924, with 5.07 in (129 mm).
  Fact 0.9: The most precipitation in one month at the University of Arizona was 7.56 in (192 mm), in July 1984.
  Fact 0.10: The most precipitation in 24 hours at the University of Arizona was 4.16 in (106 mm), on October 1, 1983.
  Fact 0.11: Annual snowfall at the University of Arizona averages 0.7 in (1.8 cm).
  Fact 0.12: The most snow in one year at the University of Arizona was 7.2 in (18 cm), in 1987.
  Fact 0.13: The most snow in one month at the University of Arizona was 6.0 in (15 cm), in January 1898 and in March 1922.
Sentence 1: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 1.0: Pima County Natural Resources, Parks and Recreation is an agency within Pima County, Arizona.
  Fact 1.1: Pima County Natural Resources, Parks and Recreation manages the natural resources, parks, and recreation offerings within Pima County.
  Fact 1.2: The natural resources, parks, and recreation offerings managed by Pima County Natural Resources, Parks and Recreation include those in Tucson, AZ.
Sentence 2: Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
  Fact 2.0: Summit is a census-designated place (CDP) in Pima County, Arizona, United States.
  Fact 2.1: The population of Summit was 3,702 at the 2000 census.

Retrieved items:
<item 1>
Geography of the United States
In central portions of the U.S., tornadoes are more common than anywhere else on Earth and touch down most commonly in the spring and summer. Deadly and
destructive hurricanes occur almost every year along the Atlantic seaboard and the Gulf of Mexico. The Appalachian region and the Midwest experience the worst
floods, though virtually no area in the U.S. is immune to flooding. The Southwest has the worst droughts; one is thought to have lasted over 500 years and to
have hurt Ancestral Pueblo peoples. The West is affected by large wildfires each year.
</item 1>

<item 2>
New York City
Winters are cold and damp, and prevailing wind patterns that blow offshore minimize the moderating effects of the Atlantic Ocean; yet the Atlantic and the
partial shielding from colder air by the Appalachians keep the city warmer in the winter than inland North American cities at similar or lesser latitudes such
as Pittsburgh, Cincinnati, and Indianapolis. The daily mean temperature in January, the area's coldest month, is 32.6 °F (0.3 °C); however, temperatures usually
drop to 10 °F (−12 °C) several times per winter, and reach 50 °F (10 °C) several days each winter month. Spring and autumn are unpredictable and can range from
chilly to warm, although they are usually mild with low humidity. Summers are typically warm to hot and humid, with a daily mean temperature of 76.5 °F (24.7
°C) in July and an average humidity level of 72%. Nighttime conditions are often exacerbated by the urban heat island phenomenon, while daytime temperatures
exceed 90 °F (32 °C) on average of 17 days each summer and in some years exceed 100 °F (38 °C).
</item 2>

<item 3>
New York City
In the warmer months, the dew point, a measure of atmospheric moisture, ranges from 57.3 °F (14.1 °C) in June to 62.0 °F (16.7 °C) in August. Extreme
temperatures have ranged from −15 °F (−26 °C), recorded on February 9, 1934, up to 106 °F (41 °C) on July 9, 1936.
</item 3>

<item 4>
Lee Vining, California
Lee Vining (formerly, Leevining, Poverty Flat, and Lakeview) is a census-designated place in Mono County, California, United States. It is located
south-southeast of Bridgeport, at an elevation of 6781 feet (2067 m). Lee Vining is located on the southwest shore of Mono Lake. The population was 222 as of
the 2010 census, down from 250 reported as of 2000 by Mono County. At the previous census (1990) the town population was 398, and at the census before that
(1980) it was 315.
</item 4>

<item 5>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 5>

<item 6>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 6>

<item 7>
Climate of Oregon
The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation
patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which
produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower
elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
</item 7>

<item 8>
Delhi
Delhi features a dry-winter humid subtropical climate (Köppen Cwa) bordering a hot semi-arid climate (Köppen BSh). The warm season lasts from 21 March to 15
June with an average daily high temperature above 39 °C (102 °F). The hottest day of the year is 22 May, with an average high of 40 °C (104 °F) and low of 28 °C
(82 °F). The cold season lasts from 26 November to 9 February with an average daily high temperature below 20 °C (68 °F). The coldest day of the year is 4
January, with an average low of 2 °C (36 °F) and high of 14 °C (57 °F). In early March, the wind direction changes from north-westerly to south-westerly. From
April to October the weather is hot. The monsoon arrives at the end of June, along with an increase in humidity.
</item 8>

<item 9>
Plymouth
Rainfall tends to be associated with Atlantic depressions or with convection. The Atlantic depressions are more vigorous in autumn and winter and most of the
rain which falls in those seasons in the south-west is from this source. Average annual rainfall is around 980 millimetres (39 in). November to March have the
highest mean wind speeds, with June to August having the lightest winds. The predominant wind direction is from the south-west.
</item 9>

<item 10>
Plymouth
Typically, the warmest day of the year (1971–2000) will achieve a temperature of 26.6 °C (80 °F), although in June 1976 the temperature reached 31.6 °C (89 °F),
the site record. On average, 4.25 days of the year will report a maximum temperature of 25.1 °C (77 °F) or above. During the winter half of the year, the
coldest night will typically fall to −4.1 °C (25 °F) although in January 1979 the temperature fell to −8.8 °C (16 °F). Typically, 18.6 nights of the year will
register an air frost.
</item 10>

<item 11>
Tucson, Arizona
Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898
and March 1922.
</item 11>

<item 12>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 12>

<item 13>
Philadelphia
The January daily average is 33.0 °F (0.6 °C), though, in a normal winter, the temperature frequently rises to 50 °F (10 °C) during thaws and dips to 10 °F (−12
°C) for 2 or 3 nights. July averages 78.1 °F (25.6 °C), although heat waves accompanied by high humidity and heat indices are frequent; highs reach or exceed 90
°F (32 °C) on 27 days of the year. The average window for freezing temperatures is November 6 thru April 2, allowing a growing season of 217 days. Early fall
and late winter are generally dry; February's average of 2.64 inches (67 mm) makes it the area's driest month. The dewpoint in the summer averages between 59.1
°F (15 °C) to 64.5 °F (18 °C).
</item 13>

<item 14>
Holmes Summit
Holmes Summit is a peak rising to , the highest elevation in the Read Mountains of the Shackleton Range in Antarctica. It was photographed from the air by the
U.S. Navy in 1967 and was surveyed by the British Antarctic Survey in the period 1968–71. In association with the names of geologists grouped in this area, it
was named by the UK Antarctic Place-Names Committee in 1971 after Professor Arthur Holmes, after whom the Holmes Hills in Palmer Land were also named.
</item 14>

<item 15>
Seattle
Autumn, winter, and early spring are frequently characterized by rain. Winters are cool and wet with December, the coolest month, averaging 40.6 °F (4.8 °C),
with 28 annual days with lows that reach the freezing mark, and 2.0 days where the temperature stays at or below freezing all day; the temperature rarely lowers
to 20 °F (−7 °C). Summers are sunny, dry and warm, with August, the warmest month, averaging 66.1 °F (18.9 °C), and with temperatures reaching 90 °F (32 °C) on
3.1 days per year, although 2011 is the most recent year to not reach 90 °F.
</item 15>

<item 16>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 16>

<item 17>
Atlantic City, New Jersey
Summers are typically warm and humid with a July daily average of 75.6 °F (24.2 °C). During this time, the city gets a sea breeze off the ocean that often makes
daytime temperatures much cooler than inland areas, making Atlantic City a prime place for beating the summer heat from June through September. Average highs
even just a few miles west of Atlantic City exceed 85 °F (29 °C) in July. Near the coast, temperatures reach or exceed 90 °F (32 °C) on an average of only 6.8
days a year, but this reaches 21 days at nearby Atlantic City Int'l.[a] Winters are cool, with January averaging 35.5 °F (2 °C). Spring and autumn are erratic,
although they are usually mild with low humidity. The average window for freezing temperatures is November 20 to March 25, allowing a growing season of 239
days. Extreme temperatures range from −9 °F (−23 °C) on February 9, 1934 to 104 °F (40 °C) on August 7, 1918.[b]
</item 17>

<item 18>
Somerset
The people of Somerset are mentioned in the Anglo-Saxon Chronicle's entry for AD 845, in the inflected form "Sumursætum", and the county is recorded in the
entry for 1015 using the same name. The archaic name Somersetshire was mentioned in the Chronicle's entry for 878. Although "Somersetshire" was in common use as
an alternative name for the county, it went out of fashion in the late 19th century, and is no longer used possibly due to the adoption of "Somerset" as the
county's official name after the establishment of the county council in 1889. As with other counties not ending in "shire," the suffix was superfluous, as there
was no need to differentiate between the county and a town within it.
</item 18>

<item 19>
Summit, Arizona
Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
</item 19>

<item 20>
Tucson, Arizona
At the University of Arizona, where records have been kept since 1894, the record maximum temperature was 115 °F (46 °C) on June 19, 1960, and July 28, 1995,
and the record minimum temperature was 6 °F (−14 °C) on January 7, 1913. There are an average of 150.1 days annually with highs of 90 °F (32 °C) or higher and
an average of 26.4 days with lows reaching or below the freezing mark. Average annual precipitation is 11.15 in (283 mm). There is an average of 49 days with
measurable precipitation. The wettest year was 1905 with 24.17 in (614 mm) and the driest year was 1924 with 5.07 in (129 mm). The most precipitation in one
month was 7.56 in (192 mm) in July 1984. The most precipitation in 24 hours was 4.16 in (106 mm) on October 1, 1983. Annual snowfall averages 0.7 in (1.8 cm).
</item 20>
=== END ITEM id=f6ced792592f3dfe ===

=== ITEM id=66979f23f4794ab3 ===
Gold sentences and facts:
Sentence 0: Donald Paul Werner (born March 8, 1953 in Appleton, Wisconsin) is a retired Major League Baseball catcher. He played during seven seasons at the major league level, playing for the Cincinnati Reds and Texas Rangers (baseball). In 1978, the Reds starting catcher, Johnny Bench, sat out 20 plus games with an injury which gave Don a starting role. On June 16 of the same year he caught the only no-hitter of Hall of Famer Tom Seaver's career. He was drafted by the Reds in the 5th round of the amateur draft. Werner played his first professional season with their Rookie League Gulf Coast Reds in 1971, and his last with Texas' Triple-A club, the Oklahoma RedHawks in .
  Fact 0.0: Donald Paul Werner was born on March 8, 1953 in Appleton, Wisconsin.
  Fact 0.1: Donald Paul Werner is a retired Major League Baseball catcher.
  Fact 0.2: Donald Paul Werner played seven seasons at the major league level.
  Fact 0.3: Donald Paul Werner played for the Cincinnati Reds and Texas Rangers.
  Fact 0.4: In 1978, Reds starting catcher Johnny Bench sat out 20 plus games with an injury, which gave Donald Paul Werner a starting role.
  Fact 0.5: On June 16, 1978, Donald Paul Werner caught the only no-hitter of Hall of Famer Tom Seaver's career.
  Fact 0.6: The Reds drafted Donald Paul Werner in the 5th round of the amateur draft.
  Fact 0.7: Donald Paul Werner played his first professional season with the Rookie League Gulf Coast Reds in 1971.
  Fact 0.8: Donald Paul Werner played his last professional season with Texas' Triple-A club, the Oklahoma RedHawks, in a year the source does not state.
Sentence 1: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 1.0: John C. Petersen was born November 2, 1842 and died July 10, 1887.
  Fact 1.1: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 1.2: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 1.3: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 1.4: John C. Petersen was re-elected the next year as a "Greenback Democrat".
  Fact 1.5: John C. Petersen was opposed by a Democrat in that re-election.
Sentence 2: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 2.0: Pulaski High School is a public high school in Pulaski, Wisconsin.
  Fact 2.1: Pulaski High School is in Brown County, Wisconsin.
  Fact 2.2: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 2.3: Pulaski High School serves students in grades 9 through 12.
  Fact 2.4: Pulaski High School's mascot is the Red Raider.
Sentence 3: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 3.0: Quinn was born in Green Bay, Wisconsin.
  Fact 3.1: Quinn was a realtor.
  Fact 3.2: Quinn served on the Green Bay Common Council.
  Fact 3.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 3.4: Quinn served on the local Board of Education.
  Fact 3.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 3.6: Quinn was a Republican.

Retrieved items:
<item 1>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 1>

<item 2>
Nepeuskun, Wisconsin
Nepeuskun, sometimes called Nepeuskin is a town in Winnebago County, Wisconsin, United States. The population was 710 at the 2010 census. The unincorporated
communities of Koro and Rush Lake are located in the town.
</item 2>

<item 3>
Wausaukee (town), Wisconsin
Wausaukee is a town in Marinette County, Wisconsin, United States. The estimated population was 573 in 2011. The Village of Wausaukee is located within the
town. The unincorporated community of Cedarville is located partially in the town.
</item 3>

<item 4>
Ivo Werner
Ivo Werner (born 19 August 1960) is a former professional tennis player originally from Czechoslovakia who competed for both his native country as well as West
Germany. Werner, who is now a tennis coach, immigrated to West Germany in 1982 and got citizenship two years later.
</item 4>

<item 5>
Calamus, Wisconsin
Calamus is a town in Dodge County, Wisconsin, United States. The population was 1,005 at the 2000 census. The unincorporated community of South Beaver Dam is
located in the town. The unincorporated community of Lost Lake is also located partially in the town.
</item 5>

<item 6>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 6>

<item 7>
Aurora, Waushara County, Wisconsin
Aurora is a town in Waushara County, Wisconsin, United States. The population was 971 at the 2000 census. The unincorporated community of Auroraville is located
in the town, and the city of Berlin is adjacent to the town.
</item 7>

<item 8>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 8>

<item 9>
Don Werner
Donald Paul Werner (born March 8, 1953 in Appleton, Wisconsin) is a retired Major League Baseball catcher. He played during seven seasons at the major league
level, playing for the Cincinnati Reds and Texas Rangers (baseball). In 1978, the Reds starting catcher, Johnny Bench, sat out 20 plus games with an injury
which gave Don a starting role. On June 16 of the same year he caught the only no-hitter of Hall of Famer Tom Seaver's career. He was drafted by the Reds in the
5th round of the amateur draft. Werner played his first professional season with their Rookie League Gulf Coast Reds in 1971, and his last with Texas' Triple-A
club, the Oklahoma RedHawks in .
</item 9>

<item 10>
Wojciechowice, Opatów County
Wojciechowice is a village in Opatów County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called
Gmina Wojciechowice. It lies approximately east of Opatów and east of the regional capital Kielce.
</item 10>
=== END ITEM id=66979f23f4794ab3 ===

=== ITEM id=b5454f7a639920fd ===
Gold sentences and facts:
Sentence 0: Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent 17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0 Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998 Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St. Louis Rams 2000 La'Roi Glover 17.0 New Orleans Saints Michael Strahan 22.5 New York Giants 2002 Jason Taylor 18.5 Miami Dolphins 2003 Michael Strahan 18.5 New York Giants Dwight Freeney 16.0 Indianapolis Colts 2005 Derrick Burgess 16.0 Oakland Raiders 2006 Shawne Merriman 17.0 San Diego Chargers 2007 Jared Allen 15.5 Kansas City Chiefs 2008 DeMarcus Ware 20.0 Dallas Cowboys 2009 Elvis Dumervil 17.0 Denver Broncos DeMarcus Ware 15.5 Dallas Cowboys 2011 Jared Allen 22.0 Minnesota Vikings 2012 J.J. Watt 20.5 Houston Texans 2013 Robert Mathis 19.5 Indianapolis Colts 2014 Justin Houston 22.0 Kansas City Chiefs 2015 J.J. Watt 17.5 Houston Texans 2016 Vic Beasley 15.5 Atlanta Falcons 2017 Chandler Jones 17.0 Arizona Cardinals
  Fact 0.0: In 1982, Doug Martin, marked with an asterisk, recorded 11.5 sacks for the Minnesota Vikings.
  Fact 0.1: In 1982, Mark Gastineau, marked with an asterisk, recorded 19.0 sacks for the New York Jets.
  Fact 0.2: In 1984, Mark Gastineau, marked with an asterisk, recorded 22.0 sacks for the New York Jets.
  Fact 0.3: In 1985, Richard Dent recorded 17.0 sacks for the Chicago Bears.
  Fact 0.4: In 1986, Lawrence Taylor recorded 20.5 sacks for the New York Giants.
  Fact 0.5: In 1986, Reggie White recorded 21.0 sacks for the Philadelphia Eagles.
  Fact 0.6: In 1986, Reggie White recorded 18.0 sacks for the Philadelphia Eagles.
  Fact 0.7: In 1986, Chris Doleman recorded 21.0 sacks for the Minnesota Vikings.
  Fact 0.8: In 1986, Derrick Thomas recorded 20.0 sacks for the Kansas City Chiefs.
  Fact 0.9: In 1991, Pat Swilling recorded 17.0 sacks for the New Orleans Saints.
  Fact 0.10: In 1991, Clyde Simmons recorded 19.0 sacks for the Philadelphia Eagles.
  Fact 0.11: In 1991, Neil Smith recorded 15.0 sacks for the Kansas City Chiefs.
  Fact 0.12: In 1991, Kevin Greene recorded 14.0 sacks for the Pittsburgh Steelers.
  Fact 0.13: In 1995, Bryce Paup recorded 17.5 sacks for the Buffalo Bills.
  Fact 0.14: In 1995, Kevin Greene recorded 14.5 sacks for the Carolina Panthers.
  Fact 0.15: In 1995, John Randle recorded 15.5 sacks for the Minnesota Vikings.
  Fact 0.16: In 1998, Michael Sinclair recorded 16.5 sacks for the Seattle Seahawks.
  Fact 0.17: In 1999, Kevin Carter recorded 17.0 sacks for the St. Louis Rams.
  Fact 0.18: In 2000, La'Roi Glover recorded 17.0 sacks for the New Orleans Saints.
  Fact 0.19: In 2000, Michael Strahan recorded 22.5 sacks for the New York Giants.
  Fact 0.20: In 2002, Jason Taylor recorded 18.5 sacks for the Miami Dolphins.
  Fact 0.21: In 2003, Michael Strahan recorded 18.5 sacks for the New York Giants.
  Fact 0.22: In 2003, Dwight Freeney recorded 16.0 sacks for the Indianapolis Colts.
  Fact 0.23: In 2005, Derrick Burgess recorded 16.0 sacks for the Oakland Raiders.
  Fact 0.24: In 2006, Shawne Merriman recorded 17.0 sacks for the San Diego Chargers.
  Fact 0.25: In 2007, Jared Allen recorded 15.5 sacks for the Kansas City Chiefs.
  Fact 0.26: In 2008, DeMarcus Ware recorded 20.0 sacks for the Dallas Cowboys.
  Fact 0.27: In 2009, Elvis Dumervil recorded 17.0 sacks for the Denver Broncos.
  Fact 0.28: In 2009, DeMarcus Ware recorded 15.5 sacks for the Dallas Cowboys.
  Fact 0.29: In 2011, Jared Allen recorded 22.0 sacks for the Minnesota Vikings.
  Fact 0.30: In 2012, J.J. Watt recorded 20.5 sacks for the Houston Texans.
  Fact 0.31: In 2013, Robert Mathis recorded 19.5 sacks for the Indianapolis Colts.
  Fact 0.32: In 2014, Justin Houston recorded 22.0 sacks for the Kansas City Chiefs.
  Fact 0.33: In 2015, J.J. Watt recorded 17.5 sacks for the Houston Texans.
  Fact 0.34: In 2016, Vic Beasley recorded 15.5 sacks for the Atlanta Falcons.
  Fact 0.35: In 2017, Chandler Jones recorded 17.0 sacks for the Arizona Cardinals.
Sentence 1: Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
  Fact 1.0: Chandler James Jones was born on February 27, 1990.
  Fact 1.1: Chandler James Jones is an American football outside linebacker.
  Fact 1.2: Chandler James Jones plays for the Arizona Cardinals of the National Football League (NFL).
  Fact 1.3: Chandler Jones was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft.
  Fact 1.4: Chandler Jones played college football at Syracuse.
  Fact 1.5: Chandler Jones is the younger brother of current UFC Light Heavyweight Champion Jon Jones.
  Fact 1.6: Chandler Jones is the younger brother of former National Football League (NFL) player Arthur Jones.

Retrieved items:
<item 1>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 1>

<item 2>
Dorian Smith
Undrafted after two years at Oregon State University, Smith spent three weeks on the Winnipeg Blue Bombers' practice roster in 2008. On February 27, 2009, Smith
signed as a free agent with the Blue Bombers and played 36 games for the blue and gold. He recorded 8 sacks in his rookie season in 2009 and was the Bombers in
2010 when they led the CFL in sacks.
</item 2>

<item 3>
Adam Timmerman
He played for the Green Bay Packers and St. Louis Rams between 1995 and 2006. A Second-team All-Pro selection in 2001, Timmerman went to four Super Bowls in his
career, winning Super Bowl XXXI with the Packers and Super Bowl XXXIV with the Rams.
</item 3>

<item 4>
NBA Defensive Player of the Year Award
Since its inception, the award has been given to 21 different players. Dikembe Mutombo and Ben Wallace have each won the award a record four times. Dwight
Howard is the only player to ever win the award in three consecutive seasons. Sidney Moncrief, Mark Eaton, Dennis Rodman, Hakeem Olajuwon, Alonzo Mourning, and
Kawhi Leonard have each won it twice. The most recent award recipient is Draymond Green of the Golden State Warriors.
</item 4>

<item 5>
Clay Matthews Jr.
He was also the oldest player to record a sack at 40 years, 282 days. Matthews was one of the first players to negotiate a large contract going into the NFL.
</item 5>

<item 6>
Clay Matthews Jr.
Matthews was drafted by the Browns out of the University of Southern California with the 12th pick in the first round of the 1978 NFL Draft. Clay was a four -
time Pro Bowler for Cleveland and was a cornerstone of the defense for well over a decade. In 1984, Clay recorded 12.0 sacks. He was present at the infamous
Browns playoff losses known as Red Right 88, The Drive, and The Fumble, that kept some very good teams from appearing in a Super Bowl. One of his most memorable
moments as a Brown was in a playoff game against the Bills on January 6, 1990. Jim Kelly and the high flying Bills offense came to Cleveland for a memorable
shootout. With only seconds left in the 4th quarter and clinging to a 34 - 30 lead, Matthews intercepted a Kelly pass on the Brown's two yard line to seal a
Cleveland victory. After the 1993 season, Clay became an Atlanta Falcon. In 1995 at the age of 39, Matthews started all 16 games for the Falcons.
</item 6>

<item 7>
National Football League team captains
Players who have been named a team captain typically have a ``C ''patch on their jerseys. There is a standard design used by all teams participating in the
captaincy program. The patches are in team colors and are worn on the front left or right breast (depending on other patches, etc. worn by the specific team).
The number of stars filled in on the patch represents the number of consecutive years that player has been named captain by that team. If they've been named
captain for longer than four years, the`` C'' on the patch is gold. Some teams (e.g. Pittsburgh and New England) do not have this patch on their jerseys but
still designate captains. In the case of the Green Bay Packers, they would use weekly captains during the regular season, but would switch to assigning captains
whenever they qualify for the playoffs.
</item 7>

<item 8>
Jon Hand
Jon Thomas Hand (born November 13, 1963) is a former professional American football player who was selected by the Indianapolis Colts in the 1st round (4th
overall) of the 1986 NFL Draft. A 6' 6", . defensive end from the University of Alabama, Hand played in nine NFL seasons, all with the Colts. During his playing
days in Indianapolis, he started 110 of 121 career games. Was named to Pro Football Weekly's All-Rookie Team and led the team in sacks three times in 1988,
1989, and 1991. In 1989 Jon was 7th in the AFC in sacks with 10 and in 1988 he led his team with 5 sacks.
</item 8>

<item 9>
Jim Ricca
James Emanuel "Big Jim" Ricca (October 8, 1927 – February 11, 2007) was a professional American football defensive tackle and guard for six seasons in the
National Football League for the Washington Redskins, Philadelphia Eagles and Detroit Lions.
</item 9>

<item 10>
2017 NFL season
The 2017 regular season's 256 games will be played over a 17 - week schedule which began on September 7. Each of the league's 32 teams plays a 16 - game
schedule, with one bye week for each team. The slate also features games on Monday nights. There are games played on Thursday, including the National Football
League Kickoff game in prime time on September 7 and games on Thanksgiving Day. The regular season will conclude with a full slate of 16 games on Sunday,
December 31, all of which will be intra -- division matchups, as it has been since 2010.
</item 10>

<item 11>
Chandler Jones
Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones
was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of
current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
</item 11>

<item 12>
List of National Football League annual sacks leaders
Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent
17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0
Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas
City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998
Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St.
</item 12>

<item 13>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Cleveland Cavaliers Position Small forward League NBA (1984 - 12 - 30) December 30, 1984 (age 33) Akron,
Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron, Ohio)
NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland Cavaliers
2010 -- 2014 Miami Heat 2014 -- present Cleveland Cavaliers Career highlights and awards 3 × NBA champion (2012, 2013, 2016) 3 × NBA Finals MVP (2012, 2013,
2016) 4 × NBA Most Valuable Player (2009, 2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008,
</item 13>

<item 14>
Johnson Bademosi
Johnson Bademosi (born July 23, 1990) is an American football cornerback and special teamer for the Houston Texans of the National Football League (NFL). He was
signed by the Cleveland Browns as an undrafted free agent in 2012. He was a member of the football, rugby, and track and field teams at Gonzaga College High
School and went on to play college football for Stanford University.
</item 14>

<item 15>
Ted Laurent
Ted Laurent (born January 1, 1988) is a Canadian football defensive lineman who is currently a member of the Hamilton Tiger-Cats of the Canadian Football
League. He was drafted in the second round in the 2011 CFL supplemental draft, costing the Edmonton Eskimos a second round draft choice in the 2012 CFL Draft.
He signed with the team on June 2, 2011. He played college football with the Ole Miss Rebels. He was awarded the Lew Hayman Trophy in 2014 for being the most
outstanding Canadian player in the East Division.
</item 15>

<item 16>
Erik Jensen (American football)
Erik Jensen (born October 11, 1980 in Appleton, Wisconsin) is a former American football tight end of the National Football League. He was drafted by the St.
Louis Rams in the seventh round of the 2004 NFL Draft. He played college football at Iowa. Jensen was also a member of the San Francisco 49ers, Pittsburgh
Steelers, Dallas Cowboys and Cincinnati Bengals.
</item 16>

<item 17>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 17>

<item 18>
Jeremy Staat
Jeremy Ray Staat (born October 10, 1976) is a former American football defensive end who played for the Pittsburgh Steelers from 1998 and the St. Louis Rams for
two games in 2003. He also played for the Los Angeles Avengers arena football team. He is a United States Marine, and has served in Iraq.
</item 18>

<item 19>
Richard Tardits
Richard Tardits (born July 30, 1965), is a former American football linebacker for the New England Patriots of the National Football League, and a former rugby
player for the United States national rugby union team. He held the record for most sacks in a career at the University of Georgia, until surpassed by David
Pollack in 2004, and he was referred to as 'Le Sack' by fans because of his French birth.
</item 19>

<item 20>
List of National Football League annual sacks leaders
Louis Rams 2000 La'Roi Glover 17.0 New Orleans Saints Michael Strahan 22.5 New York Giants 2002 Jason Taylor 18.5 Miami Dolphins 2003 Michael Strahan 18.5 New
York Giants Dwight Freeney 16.0 Indianapolis Colts 2005 Derrick Burgess 16.0 Oakland Raiders 2006 Shawne Merriman 17.0 San Diego Chargers 2007 Jared Allen 15.5
Kansas City Chiefs 2008 DeMarcus Ware 20.0 Dallas Cowboys 2009 Elvis Dumervil 17.0 Denver Broncos DeMarcus Ware 15.5 Dallas Cowboys 2011 Jared Allen 22.0
Minnesota Vikings 2012 J.J. Watt 20.5 Houston Texans 2013 Robert Mathis 19.5 Indianapolis Colts 2014 Justin Houston 22.0 Kansas City Chiefs 2015 J.J. Watt 17.5
Houston Texans 2016 Vic Beasley 15.5 Atlanta Falcons 2017 Chandler Jones 17.0 Arizona Cardinals
</item 20>
=== END ITEM id=b5454f7a639920fd ===

=== ITEM id=c39fdd166ecfb4f1 ===
Gold sentences and facts:
Sentence 0: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous Conciergerie, former palace of the kings of France, in Paris.
  Fact 0.0: The Palais des Papes in Avignon is the best complete large royal palace.
  Fact 0.1: The Royal palace of Olite is the best complete large royal palace, alongside the Palais des Papes.
  Fact 0.2: The Palais des Papes and the Royal palace of Olite were built during the 13th and 14th centuries for the kings of Navarre.
  Fact 0.3: The Malbork Castle was built for the master of the Teutonic order.
  Fact 0.4: The Malbork Castle is an example of Brick Gothic architecture.
  Fact 0.5: Partial survivals of former royal residences include the Doge's Palace of Venice.
  Fact 0.6: Partial survivals of former royal residences include the Palau de la Generalitat in Barcelona.
  Fact 0.7: The Palau de la Generalitat in Barcelona was built in the 15th century for the kings of Aragon.
  Fact 0.8: Partial survivals of former royal residences include the Conciergerie in Paris.
  Fact 0.9: The Conciergerie in Paris is a famous former palace of the kings of France.
Sentence 1: Jaulín is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 307 inhabitants.
  Fact 1.0: Jaulin is a municipality located in the province of Zaragoza, Aragon, Spain.
  Fact 1.1: According to the 2004 census (INE), Jaulin has a population of 307 inhabitants.
Sentence 2: Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and with him the rule of the House of Barcelona came to an end.
  Fact 2.0: Martin the Humane was born on 29 July 1356.
  Fact 2.1: Martin the Humane died on 31 May 1410.
  Fact 2.2: Martin the Humane was also called the Elder and the Ecclesiastic.
  Fact 2.3: Martin the Humane was King of Aragon, Valencia, Sardinia and Corsica.
  Fact 2.4: Martin the Humane was Count of Barcelona from 1396.
  Fact 2.5: Martin the Humane was King of Sicily from 1409 (as Martin II).
  Fact 2.6: Martin the Humane failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna.
  Fact 2.7: Martin the Humane's failure to secure the accession of Frederic brought the rule of the House of Barcelona to an end.

Retrieved items:
<item 1>
Gothic architecture
The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the
kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal
residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous
Conciergerie, former palace of the kings of France, in Paris.
</item 1>

<item 2>
Jaulín
Jaulín is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 307
inhabitants.
</item 2>

<item 3>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 3>

<item 4>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 4>

<item 5>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 5>

<item 6>
Graph query row:
entity: Martin the Humane
death_date: 31 May 1410
construction_date: None
relationship: RELATED_TO
connected_to: Barcelona
</item 6>

<item 7>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 7>

<item 8>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 8>

<item 9>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 9>

<item 10>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 10>
=== END ITEM id=c39fdd166ecfb4f1 ===

=== ITEM id=e26b990aae50730e ===
Gold sentences and facts:
Sentence 0: Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc. Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001 Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
  Fact 0.0: Randy Conrads attended Oregon State University.
  Fact 0.1: Randy Conrads graduated from Oregon State University in 1972 with a bachelor's degree in industrial engineering.
  Fact 0.2: Before founding Classmates Online, Inc., Conrads worked for Boeing for twenty-one years.
  Fact 0.3: Classmates.com became a very popular website.
  Fact 0.4: Conrads received many honors, including eBusiness Report's 2001 Entrepreneur of the Year.
  Fact 0.5: After he left Classmates Online, Inc., Conrads co-founded RedWeek.com.
  Fact 0.6: Conrads continues to work for RedWeek.com.
Sentence 1: Benny Beaver is the official mascot of Oregon State University and winner of the 2011 Capital One Mascot of the Year write - in campaign. The exact date of when the name was first used as the university's mascot is not known, but photographs in the school's yearbook document its use as early as the 1940s.
  Fact 1.0: Benny Beaver is the official mascot of Oregon State University.
  Fact 1.1: Benny Beaver is the winner of the 2011 Capital One Mascot of the Year write-in campaign.
  Fact 1.2: The exact date when the name was first used as the university's mascot is not known.
  Fact 1.3: Photographs in the school's yearbook document use of the name as early as the 1940s.

Retrieved items:
<item 1>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 1>

<item 2>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 2>

<item 3>
Jim McIntyre (basketball)
Reverend James McIntyre (1927 – December 10, 2005) was an American basketball player for the University of Minnesota from 1945–46 to 1948–49. A native of
Minneapolis, Minnesota, he led Patrick Henry High School to two state championships before becoming a two-time consensus All-American at Minnesota. McIntyre is
recognized as being the University of Minnesota's first true "big man." Standing at and playing the center position, he was especially large for players of the
late 1940s era. During his career, he was a two-time First Team All-Big Ten Conference and one-time Second Team All-Big Ten selection. McIntyre scored
1,223 points and had set a then-single season Minnesota scoring record of 360 points.
</item 3>

<item 4>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 4>

<item 5>
Benny Beaver
Benny Beaver is the official mascot of Oregon State University and winner of the 2011 Capital One Mascot of the Year write - in campaign. The exact date of when
the name was first used as the university's mascot is not known, but photographs in the school's yearbook document its use as early as the 1940s.
</item 5>

<item 6>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 6>

<item 7>
Randy Conrads
Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc.
Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001
Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
</item 7>

<item 8>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 8>

<item 9>
Billiken
Today, the Billiken is the official mascot of Saint Louis University and St. Louis University High School, both Jesuit institutions located in St. Louis. The
Billiken is also the official mascot of the Royal Order of Jesters, an invitation only Shriner group, affiliated with Freemasonry. The Billiken also became the
namesake of Billiken Shokai, the Japanese toy & model manufacturing company (established 1976).
</item 9>

<item 10>
Alma Mater (Illinois sculpture)
The Alma Mater is a bronze statue by sculptor Lorado Taft, a beloved symbol of the University of Illinois at Urbana-Champaign. The 10,000-pound statue depicts a
mother-figure wearing academic robes and flanked by two attendant figures representing "Learning" and "Labor", after the University's motto "Learning and
Labor." Sited at the corner of Green and Wright Streets at the heart of the campus, the statue is an iconic figure for the university and a popular backdrop for
student graduation photos. It is appreciated for its romantic, heraldic overtones and warmth of pose. The statue was removed from its site at the entrance to
the university for restoration in 2012 and was returned to its site in the spring of 2014.
</item 10>
=== END ITEM id=e26b990aae50730e ===

=== ITEM id=56567cd77f11ba4c ===
Gold sentences and facts:
Sentence 0: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 0.0: Before Luther, there had been significant earlier attempts to reform the Catholic Church, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 0.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 0.2: Luther began by criticising the sale of indulgences.
  Fact 0.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 0.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 0.5: The Protestant Reformation came to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 0.6: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 0.7: The core motivation behind the Reformation's doctrinal changes was theological.
  Fact 0.8: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 0.9: Many other factors played a part in the Reformation, including the Western Schism, which eroded loyalty to the Papacy.
  Fact 0.10: Many other factors played a part in the Reformation, including the perceived corruption of the Roman Curia.
  Fact 0.11: Many other factors played a part in the Reformation, including the impact of humanism.
  Fact 0.12: Many other factors played a part in the Reformation, including the new learning of the Renaissance that questioned much traditional thought.
Sentence 1: Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
  Fact 1.0: Many Christians still practice their traditional cultural beliefs and rituals along with Christianity.
  Fact 1.1: The Catholic Church has fused some aspects of local culture into its services.
  Fact 1.2: The singing of hymns during services has developed into a local and traditional way of singing in Sesotho, the indigenous language.
  Fact 1.3: The singing of hymns during services is also done in English.
  Fact 1.4: The traditional local way of singing hymns is a repetitive call and response style.
  Fact 1.5: In services, priests are seen dressed in local dress.
Sentence 2: Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman, disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
  Fact 2.0: Peter Agricola was born on June 29, 1525.
  Fact 2.1: Peter Agricola died on July 5 or 7, 1585.
  Fact 2.2: Peter Agricola was a German Renaissance humanist.
  Fact 2.3: Peter Agricola was an educator.
  Fact 2.4: Peter Agricola was a classical scholar.
  Fact 2.5: Peter Agricola was a theologian.
  Fact 2.6: Peter Agricola was a diplomat and statesman.
  Fact 2.7: Peter Agricola was a disciple of Martin Luther.
  Fact 2.8: Peter Agricola was a friend and collaborator of Philipp Melanchthon.
Sentence 3: Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined" (i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin. Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%) and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
  Fact 3.0: Christianity is the predominant religion in New Zealand.
  Fact 3.1: New Zealand's society is among the most secular in the world.
  Fact 3.2: In the 2013 census, 55.0% of the New Zealand population identified with one or more religions.
  Fact 3.3: In the 2013 census, 49.0% of the New Zealand population identified as Christians.
  Fact 3.4: In the 2013 census, 41.9% of the population indicated that they had no religion.
  Fact 3.5: Roman Catholicism (12.6%) is a main Christian denomination in New Zealand, by number of adherents.
  Fact 3.6: Anglicanism (11.8%) is a main Christian denomination in New Zealand, by number of adherents.
  Fact 3.7: Presbyterianism (8.5%) is a main Christian denomination in New Zealand, by number of adherents.
  Fact 3.8: 'Christian not further defined' (people identifying as Christian but not stating a denomination) is 5.5% of the population.
  Fact 3.9: The Māori-based Ringatū and Rātana religions (1.4%) are Christian in origin.
  Fact 3.10: Immigration and demographic change in recent decades has contributed to the growth of minority religions.
  Fact 3.11: Hinduism (2.1%) is a minority religion in New Zealand.
  Fact 3.12: Buddhism (1.5%) is a minority religion in New Zealand.
  Fact 3.13: Islam (1.2%) is a minority religion in New Zealand.
  Fact 3.14: Sikhism (0.5%) is a minority religion in New Zealand.
  Fact 3.15: The Auckland Region exhibited the greatest religious diversity.

Retrieved items:
<item 1>
Catholic Church in Lesotho
Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local
culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and
response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
</item 1>

<item 2>
Demographics of New Zealand
Age structure 0 -- 14 years 19.6% 15 -- 64 years 65.5% 65 and over 14.9% Sex ratio Total 0.97 males / female Under 15 1.05 males / female 15 -- 64 years 0.97
males / female 65 and over 0.87 males / female Nationality Nationality New Zealander Major ethnic European 74.0% Minor ethnic Māori 14.9% Asian 11.8% Pacific
peoples 7.4% Language Official English 96.1% Māori 3.7% New Zealand Sign Language 0.5%
</item 2>

<item 3>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 3>

<item 4>
The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints (known as the LDS Church or, informally, the Mormon Church) is a Christian restorationist church that is
considered by its members to be the restoration of the original church founded by Jesus Christ. The church is headquartered in Salt Lake City, Utah, and has
established congregations and built temples worldwide. According to the church, it has over 70,000 missionaries and a membership of nearly 16 million. It is
ranked by the National Council of Churches as the fourth - largest Christian denomination in the United States. It is the largest denomination in the Latter Day
Saint movement founded by Joseph Smith during the period of religious revival known as the Second Great Awakening.
</item 4>

<item 5>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 5>

<item 6>
New Zealand
Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the
population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main
Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined"
(i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin.
Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%)
and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
</item 6>

<item 7>
Plymouth
58.1% of the population described themselves in the 2011 census return as being at least nominally Christian and 0.8% as Muslim with all other religions
represented by less than 0.5% each. The portion of people without a religion is 32.9%; above the national average of 24.7%. 7.1% did not state their religious
belief. Since the 2001 Census, the number of Christians and Jews has decreased (-16% and -7% respectively), while all other religions have increased and
non-religious people have almost doubled in number.
</item 7>

<item 8>
Eritrea
According to recent estimates, 50% of the population adheres to Christianity, Islam 48%, while 2% of the population follows other religions including
traditional African religion and animism. According to a study made by Pew Research Center, 63% adheres to Christianity and 36% adheres to Islam. Since May
2002, the government of Eritrea has officially recognized the Eritrean Orthodox Tewahedo Church (Oriental Orthodox), Sunni Islam, the Eritrean Catholic Church
(a Metropolitanate sui juris) and the Evangelical Lutheran church. All other faiths and denominations are required to undergo a registration process. Among
other things, the government's registration system requires religious groups to submit personal information on their membership to be allowed to worship.
</item 8>

<item 9>
Protestantism
There are more than 900 million Protestants worldwide,[ad] among approximately 2.4 billion Christians.[ae] In 2010, a total of more than 800 million included
300 million in Sub-Saharan Africa, 260 million in the Americas, 140 million in Asia-Pacific region, 100 million in Europe and 2 million in Middle East-North
Africa. Protestants account for nearly forty percent of Christians worldwide and more than one tenth of the total human population. Various estimates put the
percentage of Protestants in relation to the total number of world's Christians at 33%, 36%, 36.7%, and 40%, while in relation to the world's population at
11.6% and 13%.
</item 9>

<item 10>
Eswatini
83% of the total population adheres to Christianity, making it the most common religion in Swaziland. Anglican, Protestant and indigenous African churches,
including African Zionist, constitute the majority of the Christians (40%), followed by Roman Catholicism at 20% of the population. On 18 July 2012, Ellinah
Wamukoya, was elected Anglican Bishop of Swaziland, becoming the first woman to be a bishop in Africa. 15% of the population follows traditional religions;
other non-Christian religions practised in the country include Islam (1%), the Bahá'í Faith (0.5%), and Hinduism (0.2%). There are 14 Jewish families.
</item 10>
=== END ITEM id=56567cd77f11ba4c ===

=== ITEM id=e7aea2fb4e6569fd ===
Gold sentences and facts:
Sentence 0: Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example of which is Zewail City of Science and Technology.
  Fact 0.0: Cairo University is ranked 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking).
  Fact 0.1: Cairo University is ranked 551-600 according to QS World University Rankings.
  Fact 0.2: American University in Cairo is ranked 360 according to QS World University Rankings.
  Fact 0.3: Al-Azhar University falls in the 701+ range.
  Fact 0.4: Alexandria University falls in the 701+ range.
  Fact 0.5: Ain Shams University falls in the 701+ range.
  Fact 0.6: Egypt is currently opening new research institutes to modernise research in the nation.
  Fact 0.7: The most recent example of Egypt's new research institutes is Zewail City of Science and Technology.
Sentence 1: At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School at the top of his class. He originally planned to continue his education in the United States, but then received an offer from the Conseil d’Etat to work as a legal advisor in the Ministry of Health.
  Fact 1.0: At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School.
  Fact 1.1: Ibrahim Shihata graduated at the top of his class.
  Fact 1.2: Ibrahim Shihata originally planned to continue his education in the United States.
  Fact 1.3: Ibrahim Shihata then received an offer from the Conseil d'Etat to work as a legal advisor in the Ministry of Health.

Retrieved items:
<item 1>
Brigham Young University
In 2009, the university's Marriott School of Management received a No. 5 ranking by BusinessWeek for its undergraduate programs, and its MBA program was ranked
by several sources: No. 22 ranking by BusinessWeek, No. 16 by Forbes, and No. 29 by U.S. News & World Report. Among regional schools the MBA program was ranked
No. 1 by The Wall Street Journal's most recent ranking (2007), and it was ranked No. 92 among business schools worldwide in 2009 by Financial Times. For 2009,
the university's School of Accountancy, which is housed within the Marriott School, received two No. 3 rankings for its undergraduate program—one by Public
Accounting Report and the other by U.S. News & World Report. The same two reporting agencies also ranked the school's MAcc program No. 3 and No. 8 in the
nation, respectively. In 2010, an article in the Wall Street Journal listing institutions whose graduates were the top-rated by recruiters ranked BYU No. 11.
Using 2010 fiscal year data, the Association of University Technology Managers ranked BYU No.
</item 1>

<item 2>
Islamia College University
At the foundation stone laying ceremony, Sir Roos Keppel and other British officials were present, so Haji Sahib hid his face in his sheet (Chadar) from them
and was led by Sheikh Muhammad Ibrahim to the place where he was to lay the foundation stone. After laying the stone Haji Sahib went to Tehkal and then returned
to the tribal territory.
</item 2>

<item 3>
Harvard University
Harvard has been highly ranked by many university rankings. In particular, it has consistently topped the Academic Ranking of World Universities (ARWU) since
2003, and the THE World Reputation Rankings since 2011, when the first time such league tables were published. When the QS and Times were published in
partnership as the THE-QS World University Rankings during 2004-2009, Harvard had also been regarded the first in every year. The University's undergraduate
program has been continuously among the top two in the U.S. News & World Report. In 2014, Harvard topped the University Ranking by Academic Performance (URAP).
It was ranked 8th on the 2013-2014 PayScale College Salary Report and 14th on the 2013 PayScale College Education Value Rankings. From a poll done by The
Princeton Review, Harvard is the second most commonly named "dream college", both for students and parents in 2013, and was the first nominated by parents in
2009. In 2011, the Mines ParisTech : Professional Ranking World Universities ranked Harvard 1st university in the world in terms of number of alumni holding CEO
position in Fortune Global 500 companies.
</item 3>

<item 4>
Shaker Mahmoud
Shaker Mahmoud Hamza (born 5 May 1960) is an Iraqi football midfielder who played for Iraq in the 1986 FIFA World Cup. He also played for Al-Shabab.
</item 4>

<item 5>
Reda Shehata
Reda Shehata (born January 24, 1981 in Egypt) is an Egyptian football midfielder. He is a member of the Egypt national football team.
</item 5>

<item 6>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 6>

<item 7>
University of Kansas
In the U.S. News & World Report's "America’s Best Colleges" 2016 issue, KU’s School of Engineering was ranked tied for 90th among national universities.
</item 7>

<item 8>
Egypt
Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University
Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams
University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example
of which is Zewail City of Science and Technology.
</item 8>

<item 9>
Institute of technology
University of Engineering & Technology or University of Engineering Sciences are the recognized universities that grant Bachelor's and master's degrees in
undergraduate and graduate studies respectively. The Bachelor of Science degree awarded by Universities of Engineering & Technology or University of Engineering
Sciences are 4 years full-time program after finishing 13 years of education (international high school certificate) in Pakistan known as F.Sc equivalent to
British system A-Level.
</item 9>

<item 10>
Washington University in St. Louis
In 2013, Washington University received a record 30,117 applications for a freshman class of 1,500 with an acceptance rate of 13.7%. More than 90% of incoming
freshmen whose high schools ranked were ranked in the top 10% of their high school classes. In 2006, the university ranked fourth overall and second among
private universities in the number of enrolled National Merit Scholar freshmen, according to the National Merit Scholar Corporation's annual report. In 2008,
Washington University was ranked #1 for quality of life according to The Princeton Review, among other top rankings. In addition, the Olin Business School's
undergraduate program is among the top 4 in the country. The Olin Business School's undergraduate program is also among the country's most competitive,
admitting only 14% of applicants in 2007 and ranking #1 in SAT scores with an average composite of 1492 M+CR according to BusinessWeek.
</item 10>

<item 11>
University of Kansas
The city management and urban policy program was ranked first in the nation, and the special education program second, by U.S. News & World Report's 2016
rankings. USN&WR also ranked several programs in the top 25 among U.S. universities.
</item 11>

<item 12>
London
A number of world-leading education institutions are based in London. In the 2014/15 QS World University Rankings, Imperial College London is ranked joint 2nd
in the world (alongside The University of Cambridge), University College London (UCL) is ranked 5th, and King's College London (KCL) is ranked 16th. The London
School of Economics has been described as the world's leading social science institution for both teaching and research. The London Business School is
considered one of the world's leading business schools and in 2015 its MBA programme was ranked second best in the world by the Financial Times.
</item 12>

<item 13>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 13>

<item 14>
Washington University in St. Louis
In the 2015 US News & World Report America's Best Graduate Schools, the law school is ranked 18th nationally, out of over 180 law schools. In particular, its
Clinical Education Program is currently ranked 4th in the nation. This year, the median score placed the average student in the 96th percentile of test takers.
The law school offers a full-time day program, beginning in August, for the J.D. degree. The law school is located in a state-of-the-art building,
Anheuser-Busch Hall (opened in 1997). The building combines traditional architecture, a five-story open-stacks library, an integration of indoor and outdoor
spaces, and the latest wireless and other technologies. National Jurist ranked Washington University 4th among the "25 Most Wired Law Schools."
</item 14>

<item 15>
Ibrahim Shoukry
Ibrahim Shoukry was born on September 22, 1916 in Cairo to a wealthy well-reputed Egyptian family, son of Mahmoud Pasha Shoukry.
</item 15>

<item 16>
Southampton
The University of Southampton, which was founded in 1862 and received its Royal Charter as a university in 1952, has over 22,000 students. The university is
ranked in the top 100 research universities in the world in the Academic Ranking of World Universities 2010. In 2010, the THES - QS World University Rankings
positioned the University of Southampton in the top 80 universities in the world. The university considers itself one of the top 5 research universities in the
UK. The university has a global reputation for research into engineering sciences, oceanography, chemistry, cancer sciences, sound and vibration research,
computer science and electronics, optoelectronics and textile conservation at the Textile Conservation Centre (which is due to close in October 2009.) It is
also home to the National Oceanography Centre, Southampton (NOCS), the focus of Natural Environment Research Council-funded marine research.
</item 16>

<item 17>
Florida International University College of Law
The 2017 U.S. News & World Report's ``Best Law School Rankings ''ranked the FIU College of Law at 100 in the United States. This represents an increase of more
than 51 spots since 2009.
</item 17>

<item 18>
Ibrahim Shihata
At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School at the top of his class. He originally planned to continue his
education in the United States, but then received an offer from the Conseil d’Etat to work as a legal advisor in the Ministry of Health.
</item 18>

<item 19>
Switzerland
There are 12 universities in Switzerland, ten of which are maintained at cantonal level and usually offer a range of non-technical subjects. The first
university in Switzerland was founded in 1460 in Basel (with a faculty of medicine) and has a tradition of chemical and medical research in Switzerland. The
biggest university in Switzerland is the University of Zurich with nearly 25,000 students. The two institutes sponsored by the federal government are the ETHZ
in Zürich (founded 1855) and the EPFL in Lausanne (founded 1969 as such, formerly an institute associated with the University of Lausanne) which both have an
excellent international reputation.[note 10]
</item 19>

<item 20>
Brigham Young University
For 2016, U.S. News & World Report ranked BYU as tied for 66th for national universities in the United States. A 2013 Quarterly Journal of Economics study of
where the nation's top high school students choose to enroll ranked BYU No. 21 in its peer-reviewed study. The Princeton Review has ranked BYU the best value
for college in 2007, and its library is consistently ranked in the nation's top ten — No. 1 in 2004 and No. 4 in 2007. BYU is also ranked No. 19 in the U.S.
News and World Report's "Great Schools, Great Prices" lineup, and No. 12 in lowest student-incurred debt. Due in part to the school's emphasis on undergraduate
research, in rankings for 2008-2009, BYU was ranked No. 10 nationally for the number of students who go on to earn PhDs, No. 1 nationally for students who go on
to dental school, No. 6 nationally for students who go on to law school, and No. 10 nationally for students who go on to medical school.
</item 20>
=== END ITEM id=e7aea2fb4e6569fd ===
