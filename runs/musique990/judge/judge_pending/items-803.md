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

This file has 2 items.

=== ITEM id=4f3dff241571fa13 ===
Gold sentences and facts:
Sentence 0: Lee Vining (formerly, Leevining, Poverty Flat, and Lakeview) is a census-designated place in Mono County, California, United States. It is located south-southeast of Bridgeport, at an elevation of 6781 feet (2067 m). Lee Vining is located on the southwest shore of Mono Lake. The population was 222 as of the 2010 census, down from 250 reported as of 2000 by Mono County. At the previous census (1990) the town population was 398, and at the census before that (1980) it was 315.
  Fact 0.0: Lee Vining was formerly known as Leevining, Poverty Flat, and Lakeview.
  Fact 0.1: Lee Vining is a census-designated place in Mono County, California, United States.
  Fact 0.2: Lee Vining is located south-southeast of Bridgeport.
  Fact 0.3: Lee Vining is at an elevation of 6781 feet (2067 m).
  Fact 0.4: Lee Vining is located on the southwest shore of Mono Lake.
  Fact 0.5: The population of Lee Vining was 222 as of the 2010 census.
  Fact 0.6: The population of Lee Vining was 250 as of 2000, as reported by Mono County.
  Fact 0.7: The population of Lee Vining fell from 250 in 2000 to 222 in 2010.
  Fact 0.8: At the 1990 census the town population of Lee Vining was 398.
  Fact 0.9: At the 1980 census the town population of Lee Vining was 315.
Sentence 1: The Mono Lake Committee (MLC) is an environmental organization based in Lee Vining, California in the United States. Its mission is to preserve Mono Lake, by reducing diversions of water from the Eastern Sierra watersheds by the Los Angeles Department of Water and Power (LADWP).
  Fact 1.0: The Mono Lake Committee (MLC) is an environmental organization.
  Fact 1.1: The Mono Lake Committee is based in Lee Vining, California, United States.
  Fact 1.2: The mission of the Mono Lake Committee is to preserve Mono Lake.
  Fact 1.3: The mission of the Mono Lake Committee is to reduce diversions of water from the Eastern Sierra watersheds by the Los Angeles Department of Water and Power (LADWP).

Retrieved items:
<item 1>
Lake Urana Nature Reserve
The Lake Urana Nature Reserve is a protected nature reserve situated adjacent to Lake Urana, a salt lake, that is located in the Riverina region of New South
Wales in eastern Australia. The reserve is situated near the rural locality of . The lake is shallow and intermittently filled by flooding that forms in a
natural depression. The lake fills every 10 to 20 years and retains water for several years; with no natural outflow, it is drained via evaporation.
</item 1>

<item 2>
Poe Dam
Poe Dam is a concrete gravity hydroelectric diversion dam on the North Fork Feather River, about north of Lake Oroville in Butte County, California in the
United States. Completed in 1959, the dam is the lowermost component of the Pacific Gas and Electric Company's Feather River Canyon Power Project, a system of
10 hydroelectric stations along the North Fork. The dam is high and long, with water flows controlled by four radial gates.
</item 2>

<item 3>
Ramsey Crossing, California
Ramsey Crossing is an unincorporated community in Placer County, California. Ramsey Crossing is located in Long Canyon, north of Devil Peak. It lies at an
elevation of 3681 feet (1122 m).
</item 3>

<item 4>
Guam
Guam (i/ˈɡwɑːm/ or /ˈɡwɒm/; Chamorro: Guåhån;[needs IPA] formally the Territory of Guam) is an unincorporated and organized territory of the United States.
Located in the northwestern Pacific Ocean, Guam is one of five American territories with an established civilian government. The capital city is Hagåtña, and
the most populous city is Dededo. In 2015, 161,785 people resided on Guam. Guamanians are American citizens by birth. Guam has an area of 544 km2 (210 sq mi)
and a density of 297/km² (770/sq mi). It is the largest and southernmost of the Mariana Islands, and the largest island in Micronesia. Among its municipalities,
Mongmong-Toto-Maite has the highest density at 1,425/km² (3,691/sq mi), whereas Inarajan and Umatac have the lowest density at 47/km² (119/sq mi). The highest
point is Mount Lamlam at 406 meters (1,332 ft) above sea level.
</item 4>

<item 5>
International Commission on Stratigraphy
It is a subordinate body of the International Union of Geological Sciences—of which it is the largest body within the organisation—and of which it is
essentially a permanent working subcommittee that meets far more regularly than the quadrennial meetings scheduled by the IUGS, when it meets as a congress or
membership of the whole.
</item 5>

<item 6>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 6>

<item 7>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 7>

<item 8>
Montes Carpatus
Montes Carpatus is a mountain range that forms the southern edge of the Mare Imbrium on the Moon. The selenographic coordinates of this range are 14.5° N, 24.4°
W, and the formation has an overall diameter of . They were named by astronomer Johann Heinrich von Mädler after the Carpathian Mountains in Central Europe.
</item 8>

<item 9>
Mono Lake Committee
The Mono Lake Committee (MLC) is an environmental organization based in Lee Vining, California in the United States. Its mission is to preserve Mono Lake, by
reducing diversions of water from the Eastern Sierra watersheds by the Los Angeles Department of Water and Power (LADWP).
</item 9>

<item 10>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 10>

<item 11>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 11>

<item 12>
Bozeman, Montana
Bozeman is a city in and the seat of Gallatin County, Montana, United States. Located in southwest Montana, the 2010 census put Bozeman's population at 37,280
and by 2016 the population rose to 45,250, making it the fourth largest city in Montana. It is the principal city of the Bozeman, MT Micropolitan Statistical
Area, consisting of all of Gallatin County with a population of 97,304. It is the largest Micropolitan Statistical Area in Montana and is the third largest of
all of Montana's statistical areas.The city is named after John M. Bozeman who established the Bozeman Trail and was a founder of the town in August 1864. The
town became incorporated in April 1883 with a city council form of government and in January 1922 transitioned to its current city manager/city commission form
of government. Bozeman was elected an All-America City in 2001 by the National Civic League.Bozeman is home to Montana State University. The local newspaper is
the Bozeman Daily Chronicle, and the city is served by Bozeman Yellowstone International Airport.
</item 12>

<item 13>
Lac-Matapédia, Quebec
Lac-Matapédia is an unorganized territory in the Bas-Saint-Laurent region of Quebec, Canada. It is named after and located on the northern shores of Lake
Matapedia in the Matapédia Valley.
</item 13>

<item 14>
Mammoth, Missouri
Mammoth is an unincorporated community in Ozark County, Missouri, United States. Mammoth is located along Missouri Route T south-southeast of Gainesville.
Mammoth is situated on the confluence of the Possum Walk Creek flowing into Lick Creek. The mouth of Little Creek is located northwest of Mammoth on Lick Creek.
</item 14>

<item 15>
Mission San Francisco de Asís
Mission San Francisco de Asís, or Mission Dolores, is the oldest surviving structure in San Francisco and the sixth religious settlement established as part of
the California chain of missions. The Mission was founded on October 9, 1776, by Lieutenant José Joaquin Moraga and Francisco Palóu (a companion of Junípero
Serra), both members of the de Anza Expedition, which had been charged with bringing Spanish settlers to Alta (upper) California, and evangelizing the local
Natives, the Ohlone. Some of the Mission's buildings have been turned into business including a print shop, and several saloons.
</item 15>

<item 16>
Upper Town, California
Upper Town is an unincorporated community in Mono County, California. It is located about northeast of Bridgeport, at an elevation of 8061 feet (2457 m).
</item 16>

<item 17>
McLean Glacier
McLean Glacier () is a tributary glacier located north of Mount Hemphill in the southwest part of the Anare Mountains, Antarctica, draining west and entering
the lower part of Ebbe Glacier just south of Beaman Glacier. It was named by the Advisory Committee on Antarctic Names for Kenneth S. McLean, a topographic
engineer with the United States Geological Survey Topo East–West party that surveyed this area in the 1962–63 season.
</item 17>

<item 18>
Mariposa Grove
Mariposa Grove is a sequoia grove located near Wawona, California, United States, in the southernmost part of Yosemite National Park. It is the largest grove of
Giant Sequoias in the park, with several hundred mature examples of the tree. Two of its trees are among the 30 largest Giant Sequoias in the world. The grove
closed on July 6, 2015 for a restoration project and reopened on June 15, 2018.
</item 18>

<item 19>
Howard Mill, California
Howard Mill (also, Howard Mill Station) is a former settlement in Lake County, California. It was located southwest of Three Crossing, at an elevation of 3514
feet (1071 m). Howard Mill still appeared on maps as of 1951.
</item 19>

<item 20>
East Lake (Oregon)
East Lake is one of the twin lakes that occupy part of the Newberry Crater or caldera in Central Oregon, United States. It is located in the Deschutes National
Forest near the city of La Pine. The caldera was formed over 500,000 years ago from volcanic eruptions. East Lake's water comes from snow melt, rain fall, and
hot springs only. The average depth is , at the deepest point, and covers . East Lake is about higher in elevation and is to the east of its twin, Paulina Lake.
</item 20>

<item 21>
Silver Lake (Harrisville, New Hampshire)
Silver Lake is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Harrisville and Nelson. Water from Silver
Lake flows via Minnewawa Brook and The Branch to the Ashuelot River, a tributary of the Connecticut River.
</item 21>

<item 22>
The Monterey County Herald
In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization
plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
</item 22>

<item 23>
Lee Vining, California
Lee Vining (formerly, Leevining, Poverty Flat, and Lakeview) is a census-designated place in Mono County, California, United States. It is located
south-southeast of Bridgeport, at an elevation of 6781 feet (2067 m). Lee Vining is located on the southwest shore of Mono Lake. The population was 222 as of
the 2010 census, down from 250 reported as of 2000 by Mono County. At the previous census (1990) the town population was 398, and at the census before that
(1980) it was 315.
</item 23>

<item 24>
Mission San Carlos Borromeo de Carmelo
Mission San Carlos Borromeo de Carmelo The façade of the capilla (chapel) at Mission San Carlos Borromeo de Carmelo. Location in the Monterey Peninsula Location
3080 Rio Rd. Carmel - by - the - Sea, California, 93923 Coordinates 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861
Coordinates: 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861 Name as founded La Misión San Carlos Borromeo del Río
Carmelo English translation The Mission of Saint Charles Borromeo of the Carmel River Patron Saint Charles Borromeo Nickname (s) ``Father of the Alta California
Missions ''Founding date June 3,
</item 24>

<item 25>
E Township, Maine
E is an unincorporated township located in Aroostook County, Maine, United States. It is part of the Central Aroostook Unorganized Territory and borders the
towns of Blaine to the east and Westfield to the north. As of the 1990 census, when it was still organized as a plantation, E Plantation had 64 residents.
However, in 1990 its residents decided to disorganize the community and give up control to the state in an effort to reduce taxes. K–12 education for the
community is provided by Maine School Administrative District 42, which also serves neighboring Blaine and Mars Hill. However, because E Plantation withdrew
from the school district following its disorganization, its students are tuitioned.
</item 25>

<item 26>
Montana
Montana i/mɒnˈtænə/ is a state in the Western region of the United States. The state's name is derived from the Spanish word montaña (mountain). Montana has
several nicknames, although none official, including "Big Sky Country" and "The Treasure State", and slogans that include "Land of the Shining Mountains" and
more recently "The Last Best Place". Montana is ranked 4th in size, but 44th in population and 48th in population density of the 50 United States. The western
third of Montana contains numerous mountain ranges. Smaller island ranges are found throughout the state. In total, 77 named ranges are part of the Rocky
Mountains.
</item 26>

<item 27>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 27>

<item 28>
Stone Lakes National Wildlife Refuge
The Stone Lakes National Wildlife Refuge, located south of Sacramento, California, lies within the Sacramento-San Joaquin delta, the destination of thousands of
migrating waterfowl, shorebirds, and other water birds. The refuge was established in 1994.
</item 28>

<item 29>
Antelope Wells, New Mexico
Antelope Wells is a small unincorporated community in Hidalgo County, New Mexico, United States. The community is located along the Mexico – United States
border, in the New Mexico Bootheel region, located across the border from the small settlement of El Berrendo, Chihuahua, Mexico. Despite its name, there are
neither antelope nor wells in the area. The name comes from an old ranch, located north of the current community. The only inhabitants of the community are
United States Customs and Border Protection employees.
</item 29>

<item 30>
Montana
Montana contains thousands of named rivers and creeks, 450 miles (720 km) of which are known for "blue-ribbon" trout fishing. Montana's water resources provide
for recreation, hydropower, crop and forage irrigation, mining, and water for human consumption. Montana is one of few geographic areas in the world whose
rivers form parts of three major watersheds (i.e. where two continental divides intersect). Its rivers feed the Pacific Ocean, the Gulf of Mexico, and Hudson
Bay. The watersheds divide at Triple Divide Peak in Glacier National Park.
</item 30>

<item 31>
Lumaco
Lumaco is a town and commune in Malleco Province in the Araucanía Region of Chile. Its name in Mapudungun means "water of "luma"". Lumaco is located to
northeast of Temuco and from Angol. It shares a boundary to the north with the communes of Purén and Los Sauces, to the east with Traiguén and Galvarino, to the
south with Cholchol and Carahue in Cautin Province, and the west with Tirúa and Contulmo in the Arauco Province of the Biobío Region.
</item 31>

<item 32>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 32>

<item 33>
Old Mammoth, California
Old Mammoth is a former unincorporated community now incorporated in Mammoth Lakes in Mono County, California. It lies at an elevation of 8015 feet (2443 m).
</item 33>

<item 34>
Mission San Juan Capistrano
Mission San Juan Capistrano Mission San Juan Capistrano Location in California Mission San Juan Capistrano (the US) Show map of California Show map of the US
Show all Location 26801 Ortega Hwy.
</item 34>

<item 35>
Otzoloapan
Otzoloapan Municipality is a municipality located at the southeast of the State of Mexico. The name is from the Náhuatl 'Oceloapan' which means "river of
lynxes". It is located in the southwest part of the state bordering the state of Michoacán.
</item 35>

<item 36>
Mollhausen Mountains
The Mollhausen Mountains are found in the Mojave Desert of California in the United States. The small range is found south of Interstate 15 southwest of the
town of Baker. The mountains are located at the northwestern edge of the Devils Playground and south of the Soda Mountains.
</item 36>

<item 37>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 37>

<item 38>
Woodchuck Lodge
Woodchuck Lodge, also known as John Burroughs Memorial State Historic Site is in Roxbury in the western Catskills of Delaware County, New York, was a summertime
home of naturalist John Burroughs. He is buried here, at the foot of a rock on which he played as a child. From the gravesite one has a panoramic view of
mountains.
</item 38>

<item 39>
Middletown High School (California)
Middletown High School (MHS) is a small public high school located in Middletown, California, United States. It is the only comprehensive high school in the
Middletown Unified School District.
</item 39>

<item 40>
Lemmon Valley, Nevada
Lemmon Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 5,040 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010 it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 40>

<item 41>
Mount Meigs Campus
The Mount Meigs Campus is a juvenile corrections facility of the Alabama Department of Youth Services located in Mount Meigs, unincorporated Montgomery County;
the campus serves as the agency's administrative headquarters. The campus, which can house 264 boys, is next to Interstate 85 North and about east of Downtown
Montgomery. Since 2015, the separate J. Walter Wood Treatment facility for 24 girls is also located in the Mount Meigs Campus.
</item 41>

<item 42>
McCormack, Minnesota
McCormack is an unorganized territory in Saint Louis County, Minnesota, United States; located near Hibbing and Balkan Township. The population was 237 at the
2000 census.
</item 42>

<item 43>
Santa Monica, California
Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the
area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two
different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast
day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were
reminiscent of the tears that Saint Monica shed over her son's early impiety.
</item 43>

<item 44>
Lake George, New York
Lake George is a town in Warren County, New York, United States. The population was 3,578 at the 2000 census. The town is named after the lake, Lake George.
Within the town is a village also named Lake George. The town is part of the Glens Falls Metropolitan Statistical Area.
</item 44>

<item 45>
Favre Lake (Nevada)
Favre Lake is a glacial tarn in the Ruby Mountains of Elko County, Nevada, United States. It is within the Ruby Mountains Wilderness, which is administered by
the Ruby Mountains Ranger District of the Humboldt-Toiyabe National Forest. The lake is located at the head of Kleckner Canyon, at approximately , and at an
elevation of 9511 feet (2899 m). It has an area of approximately 19 acres (7.7 hectares), and a depth of up to 45 feet (13.7 m). It is one of the sources of
Kleckner Creek, which after exiting the mountains merges with other streams to form the South Fork of the Humboldt River.
</item 45>

<item 46>
Seama, New Mexico
Seama is a census-designated place (CDP) in Cibola County, New Mexico, United States. The population was 465 at the 2010 census.
</item 46>

<item 47>
Beaverdell
Beaverdell is an unincorporated settlement in the Monashee Country of the Southern Interior of British Columbia, Canada, which lies to the east of the Okanagan
Valley and north of the Boundary Country region. It is located midway along the West Kettle River between Kelowna and Rock Creek along British Columbia Highway
33.
</item 47>

<item 48>
Crowley Lake
Crowley Lake is a reservoir on the upper Owens River in southern Mono County, California, in the United States. Crowley Lake is 15 miles south of Mammoth Lakes.
</item 48>

<item 49>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 49>

<item 50>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 50>

<item 51>
Harrison New York Temple
The Harrison New York Temple, previously known as the White Plains New York Temple, was a planned temple of The Church of Jesus Christ of Latter-day Saints (LDS
Church) that was to be constructed in Harrison, New York. Construction of the temple was to take place on a 24-acre site purchased by the LDS Church at the
intersection of Interstate 287 and Hutchinson River Parkway. Reportedly, efforts had been underway until 2004, but construction was never started and eventually
suspended. After delays by lawsuits and objections by local officials, this temple was removed from the list on the LDS Church's official temple website soon
after the dedication of the Manhattan New York Temple. Any decision to build a temple on this site would constitute a new announcement.
</item 51>

<item 52>
Toiyabe Range
The Toiyabe Range is a mountain range in Lander and Nye counties, Nevada, United States. Most of the range is included within the Humboldt-Toiyabe National
Forest. The highest point in the range, near its southern end, is Arc Dome (11,788 feet, 3592 m), an area protected as the Arc Dome Wilderness. The highest
point in Lander County, Bunker Hill, is also located within the Toiyabe Range. The range starts in northwestern Nye County north of Tonopah, Nevada and runs
approximately 120 miles (190 km) north-northeast into southern Lander County, making it the second longest range in the state.
</item 52>

<item 53>
Monmouth-Roseville High School
Monmouth-Roseville High School, or MRHS, is a public four-year high school located at 325 West 1st Avenue in Monmouth, Illinois, a city of Warren County,
Illinois, in the Midwestern United States. MRHS is part of Monmouth-Roseville Community Unit School District 238, which also includes Monmouth-Roseville Junior
High School, Central Intermediate School, Harding Primary School, and Lincoln Early Childhood School. The campus is located in Monmouth, IL, 17 miles west of
Galesburg, Illinois, and serves a mixed city, village, and rural residential community. The school is in the Galesburg micropolitan statistical area which
includes all of Knox and Warren counties. The school is located less than 1 mile from Monmouth College.
</item 53>

<item 54>
Dolores, Colorado
The Town of Dolores is a Statutory Town in Montezuma County, Colorado, United States. The population was 936 at the 2010 census. It is one of three incorporated
municipalities in the county.
</item 54>

<item 55>
Mount Macelwane
Mount Macelwane () is the highest peak in the eastern part of the Nash Hills of Antarctica. The peak was positioned by the U.S. Ellsworth–Byrd Traverse Party on
December 14, 1958, and named for Reverend James B. Macelwane, S.J., first chairman of the Technical Panel for Seismology and Gravity of the U.S. National
Committee for the International Geophysical Year, as set up by the National Academy of Sciences. It lies within the Chilean Antarctic Territory.
</item 55>

<item 56>
Wheatland, California
Wheatland is the second-largest city by population in Yuba County, California, United States. The population was 3,456 at the 2010 census, up from 2,275 at the
2000 census. Wheatland is located southeast of Marysville.
</item 56>

<item 57>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 57>

<item 58>
Spring Mountain District AVA
The Spring Mountain District AVA is an American Viticultural Area located in the Napa Valley AVA in California. Spring Mountain District AVA was officially
established as an American Viticulture Area in 1993. Encompassed within its bounds are about , of which about are planted to vineyards. Given the small crop
yields on hillsides, the region represents less than 2% of Napa Valley wine. Currently the region has just over 30 winegrowers.
</item 58>

<item 59>
Santiago Dam
Santiago Dam (also known as Santiago Creek Dam) is an earth/rockfill dam across Santiago Creek in Orange County, in the U.S. state of California, forming Irvine
Lake. The earth dam and its reservoir serve for flood control and recreational purposes. It lies upstream (southeast) from the city of Orange and north of
Irvine. Irvine Lake is the largest body of fresh water entirely in Orange County.
</item 59>

<item 60>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 60>

<item 61>
Naval Auxiliary Landing Field San Clemente Island
Naval Auxiliary Landing Field (NALF) San Clemente Island , also known as Frederick Sherman Field, is a military airport located on San Clemente Island, in Los
Angeles County, California, USA. It has been owned by the United States Navy since 1937, but came into its current importance during the past decade. It is the
Navy's only remaining live fire range. San Clemente is the southernmost Channel Island, covering 57 square miles (150 km²). The island is approximately 21 nmi
(39 km) long and is 4.5 nmi (8 km) across at its widest point. It lies 55 nmi (102 km) south of Long Beach and 68 nmi (130 km) west of San Diego, California.
</item 61>

<item 62>
Huntington Lake
Huntington Lake is a reservoir in Fresno County, California on Big Creek, located in the Sierra Nevada at an elevation of 2,120 meters (6955 ft). Several
smaller streams also flow into the lake and it receives additional water from the underground tunnels of Southern California Edison's Big Creek hydroelectric
project. Water from the lake flows into Big Creek, but some is diverted by underground tunnels to the Eastwood Powerhouse, which discharges into Shaver Lake.
</item 62>

<item 63>
San Francisco Bay Area
The`` North Bay'' includes Marin, Sonoma, Napa, and Solano counties, and is the largest and least populated subregion. The western counties of Marin and Sonoma
are encased by the Pacific Ocean on the west and the bay on the east, and are characterized by its mountainous and woody terrain. Sonoma and Napa counties are
known internationally for their grape vineyards and wineries, and Solano county to the east, centered around Vallejo, is the fastest growing region in the Bay
Area.
</item 63>

<item 64>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 64>

<item 65>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 65>

<item 66>
Upper Klamath Lake
Upper Klamath Lake (sometimes called Klamath Lake) (Klamath:? ews, ``lake '') is a large, shallow freshwater lake east of the Cascade Range in south - central
Oregon in the United States. The largest body of fresh water by surface area in Oregon, it is approximately 25 miles (40 km) long and 8 miles (13 km) wide and
extends northwest from the city of Klamath Falls. It sits at an average elevation of 4,140 feet (1,260 m).
</item 66>

<item 67>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 67>

<item 68>
Minnesota State Capitol
The Minnesota State Capitol is the seat of government for the U.S. state of Minnesota, in its capital city of Saint Paul. It houses the Minnesota Senate,
Minnesota House of Representatives, the office of the Attorney General and the office of the Governor. The building also includes a chamber for the Minnesota
Supreme Court, although court activities usually take place in the neighboring Minnesota Judicial Center.
</item 68>

<item 69>
Lime Kiln Valley AVA
The Lime Kiln Valley AVA is an American Viticultural Area located in the larger Cienega Valley AVA in San Benito County, California. This appellation spans and
was granted AVA status in 1982. The soil in the region is composed of foundations of limestone and dolomite with sandy, gravelly loam above. The area has a wide
diurnal temperature variation of up to , with daytime temperatures in to range during the summer growing seasons. The AVA is home to old vine Mourvedre
plantings.
</item 69>

<item 70>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 70>

<item 71>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 71>

<item 72>
Mount Clarence King
Mount Clarence King, located in the Kings Canyon National Park, is named for Clarence King, who worked on the Whitney Survey, the first geological survey of
California. King later became the first chief of the United States Geological Survey.
</item 72>

<item 73>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 73>

<item 74>
Navacerrada Dam
Navacerrada Dam is a reservoir at Navacerrada in the Community of Madrid, Spain. At an elevation of 1200 m, its maximum surface area is .
</item 74>

<item 75>
Lake Helena
Lake Helena is a body of water along Prickly Pear Creek in the Helena Valley of Lewis and Clark County in southwestern Montana. It is in size and is above sea
level.
</item 75>

<item 76>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 76>

<item 77>
San Clemente, Chile
San Clemente is a city and commune administered by the municipality of San Clemente, located in the Talca Province of Chile's Maule Region.
</item 77>

<item 78>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 78>

<item 79>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 79>

<item 80>
Copake Lake, New York
Copake Lake is a community (and census-designated place) in southern Columbia County, New York, United States. The population was 823 at the 2010 census.
</item 80>

<item 81>
Elephant Butte, New Mexico
Elephant Butte is a city in Sierra County, New Mexico, United States, near Elephant Butte Reservoir and State Park. The population was 1,390 at the 2000 census.
</item 81>

<item 82>
Enloe Dam and Powerplant
The Enloe Dam, also known as the Similkameen Dam, and its powerplant are located on the Similkameen River about west-northwest of Oroville, Washington. Located
just above Similkameen (Coyote) Falls, the concrete arch-gravity dam stands about high, with a crest length of about , built between 1916 and 1923. The dam was
named after the president of the Okanogan Valley Power Company, Eugene Enloe. The dam was operated to generate power at its powerplant, located about downstream
from the dam. Lacking fish ladders, Enloe Dam blocks fish passage and completely extirpated anadromous fish migration into the upper reaches of the Similkameen
River and its tributaries in Canada.
</item 82>

<item 83>
First Battle of Mesilla
Following the secession of Texas in February 1861 and its joining the Confederacy, a battalion of the 2nd Texas Mounted Rifles under Lieutenant Colonel John R.
Baylor was sent to occupy the series of forts along the western Texas frontier which had been abandoned by the Union Army. Baylor's orders from the Department
of Texas commander, Colonel Earl Van Dorn, allowed him to advance into New Mexico in order to attack the Union forts along the Rio Grande if he thought the
situation called for such measures. Convinced that the Union force at Fort Fillmore would soon attack, Baylor decided to take the initiative and launch an
attack of his own.
</item 83>

<item 84>
Clayton Lake State Park
Visitor activities include picnicking, camping, and fishing at the lake, as well as viewing one of the most extensive dinosaur trackways in North America.
Clayton Lake was created by the New Mexico Department of Game and Fish in 1955 as a fishing lake and winter waterfowl resting area.
</item 84>

<item 85>
Pangi Territory
Pangi Territory is an administrative area in Maniema Province of the Democratic Republic of the Congo. The headquarters is the town of Pangi.
</item 85>

<item 86>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 86>

<item 87>
Mission Nuestra Señora de la Soledad
Mission Nuestra Señora de la Soledad, known colloquially as the Soledad Mission or Mission Soledad, is a Spanish mission located near the present - day town of
Soledad, California. The mission was founded by the Franciscan order on October 9, 1791 to convert the Native Americans living in the area to Catholicism. It
was the thirteenth of California's Spanish missions, and is named for Mary, Our Lady of Solitude. The town of Soledad is named for the mission.
</item 87>

<item 88>
Rochester Community Schools (Michigan)
Rochester Community Schools District serves Rochester, the majority of both Oakland Township, and Rochester Hills, as well as parts of Orion Township and Auburn
Hills in northeast Oakland County and parts of Shelby Township and Washington Township in northwest Macomb County, in the U.S. state of Michigan. It currently
has upwards of 14,500 students in 21 buildings, all located in Rochester Hills and Oakland Township, Michigan. The Administration Center is located in the city
of Rochester.
</item 88>

<item 89>
Whitmore Hot Springs, California
Whitmore Hot Springs (formerly, Whitmore Tubs and Whitmore Tub Spring) is an unincorporated community in Mono County, California. It is located in the Long
Valley north-northeast of Mount Morrison, at an elevation of .
</item 89>

<item 90>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 90>

<item 91>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 91>

<item 92>
List of territorial entities where German is an official language
370 32,075 (85.8%) 5,200 (13.9%) De jure sole nationwide official language Total 109,787,669 87,875,432 9,368,946 Total speakers: 97,244,378
</item 92>

<item 93>
Montana
However, at the state level, the pattern of split ticket voting and divided government holds. Democrats currently hold one of the state's U.S. Senate seats, as
well as four of the five statewide offices (Governor, Superintendent of Public Instruction, Secretary of State and State Auditor). The lone congressional
district has been Republican since 1996 and in 2014 Steve Daines won one of the state's Senate seats for the GOP. The Legislative branch had split party control
between the house and senate most years between 2004 and 2010, when the mid-term elections returned both branches to Republican control. The state Senate is, as
of 2015, controlled by the Republicans 29 to 21, and the State House of Representatives at 59 to 41.
</item 93>

<item 94>
Clements, California
Clements is an unincorporated community in San Joaquin County, California, United States. Clements is located on California State Route 12 and California State
Route 88 east-northeast of Lodi. Although it is unincorporated, Clements has a post office with ZIP code 95227.
</item 94>

<item 95>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 95>

<item 96>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 96>

<item 97>
List of territorial entities where English is an official language
The following is a list of territories where English is an official language, that is, a language used in citizen interactions with government officials. In
2015, there were 54 sovereign states and 27 non-sovereign entities where English was an official language. Many country subdivisions have declared English an
official language at the local or regional level.
</item 97>

<item 98>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 98>

<item 99>
Kiri Territory
Kiri Territory is an administrative region in the Mai-Ndombe District of Bandundu Province, Democratic Republic of the Congo. The headquarters is the town of
Kiri.
</item 99>

<item 100>
Silver Lake (Madison, New Hampshire)
Silver Lake is a water body located in Carroll County in eastern New Hampshire, United States, in the town of Madison. The village of Silver Lake within Madison
lies at the north end of the lake. Water from Silver Lake flows via the West Branch, through the Ossipee Pine Barrens to Ossipee Lake and ultimately to the Saco
River in Maine.
</item 100>
=== END ITEM id=4f3dff241571fa13 ===

=== ITEM id=ce38f811e8dfe55d ===
Gold sentences and facts:
Sentence 0: Auctor is Latin for author or originator. The term is used in Scholasticism for a "renowned scholar", and in biological taxonomy for the scientist describing a species or other taxon. The term is widely replaced by author in English-language works.
  Fact 0.0: Auctor is Latin for author or originator.
  Fact 0.1: The term 'auctor' is used in Scholasticism for a 'renowned scholar'.
  Fact 0.2: The term 'auctor' is used in biological taxonomy for the scientist describing a species or other taxon.
  Fact 0.3: The term 'auctor' is widely replaced by 'author' in English-language works.
Sentence 1: Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to Hildegard.
  Fact 1.0: Rotrude was also referred to as Hruodrud or Hruodhaid.
  Fact 1.1: Rotrude was born in 775 or 778.
  Fact 1.2: Rotrude died on 6 June 810.
  Fact 1.3: Rotrude was a Frankish princess.
  Fact 1.4: Rotrude was the second daughter of Charlemagne.
  Fact 1.5: Rotrude's mother was Hildegard, whom Charlemagne married.
Sentence 2: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 2.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the 'Carolingian Renaissance'.
  Fact 2.1: Literacy increased during the Carolingian Renaissance.
  Fact 2.2: Development in the arts, architecture and jurisprudence increased during the Carolingian Renaissance.
  Fact 2.3: Liturgical and scriptural studies increased during the Carolingian Renaissance.
  Fact 2.4: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 2.5: Alcuin brought the education available in the monasteries of Northumbria.
  Fact 2.6: Charlemagne's chancery, or writing office, made use of a new script known today as Carolingian minuscule.
  Fact 2.7: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 2.8: Charlemagne sponsored changes in church liturgy.
  Fact 2.9: Charlemagne imposed the Roman form of church service on his domains.
  Fact 2.10: Charlemagne sponsored the use of Gregorian chant in liturgical music for the churches.
  Fact 2.11: An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 2.12: This copying, correcting, and dissemination aimed at encouraging learning.
  Fact 2.13: New works on religious topics and schoolbooks were also produced.
  Fact 2.14: Grammarians of the period modified the Latin language.
  Fact 2.15: Grammarians changed Latin from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government.
  Fact 2.16: By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.

Retrieved items:
<item 1>
Old English
Old English is a West Germanic language, developing out of Ingvaeonic (also known as North Sea Germanic) dialects from the 5th century. It came to be spoken
over most of the territory of the Anglo-Saxon kingdoms which became the Kingdom of England. This included most of present-day England, as well as part of what
is now southeastern Scotland, which for several centuries belonged to the Anglo-Saxon kingdom of Northumbria. Other parts of the island – Wales and most of
Scotland – continued to use Celtic languages, except in the areas of Scandinavian settlements where Old Norse was spoken. Celtic speech also remained
established in certain parts of England: Medieval Cornish was spoken all over Cornwall and in adjacent parts of Devon, while Cumbric survived perhaps to the
12th century in parts of Cumbria, and Welsh may have been spoken on the English side of the Anglo-Welsh border. Norse was also widely spoken in the parts of
England which fell under Danish law.
</item 1>

<item 2>
Rotrude
Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to
Hildegard.
</item 2>

<item 3>
Middle Ages
Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did
development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen
and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as
Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy,
imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for
scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of
the Roman Empire into a more flexible form to fit the needs of the church and government.
</item 3>

<item 4>
Mildrith
Mildrith was the daughter of King Merewalh of Magonsaete, a sub-kingdom of Mercia, and Domne Eafe (also sometimes named as Saint Eormenburga), herself the great
granddaughter of King Æthelberht of Kent, and as such appearing in the so-called Kentish Royal Legend.
</item 4>

<item 5>
Middle Ages
Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and
comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de
geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth
(d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von
Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the
kings of England.
</item 5>

<item 6>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 6>

<item 7>
Auctor
Auctor is Latin for author or originator. The term is used in Scholasticism for a "renowned scholar", and in biological taxonomy for the scientist describing a
species or other taxon. The term is widely replaced by author in English-language works.
</item 7>

<item 8>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 8>

<item 9>
Old English
A later literary standard, dating from the later 10th century, arose under the influence of Bishop Æthelwold of Winchester, and was followed by such writers as
the prolific Ælfric of Eynsham ("the Grammarian"). This form of the language is known as the "Winchester standard", or more commonly as Late West Saxon. It is
considered to represent the "classical" form of Old English. It retained its position of prestige until the time of the Norman Conquest, after which English
ceased for a time to be of importance as a literary language.
</item 9>

<item 10>
The Woman in the Advocate's Gown
The Woman in the Advocate's Gown (German: Die Frau im Talar) is a 1929 Norwegian-German silent drama film directed by Adolf Trotz and starring Aud Egede-Nissen,
Paul Richter and Fritz Kortner. A female lawyer commits suicide after discovering the forgery case she is prosecuting had been committed by her own father.
</item 10>
=== END ITEM id=ce38f811e8dfe55d ===
