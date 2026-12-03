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

=== ITEM id=3a57fd13a3572e86 ===
Gold sentences and facts:
Sentence 0: In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
  Fact 0.0: In 1964, CBS established its own UK distribution.
  Fact 0.1: In 1964, CBS established its own UK distribution with the acquisition of Oriole Records.
Sentence 1: Then Came Bronson is an American adventure/drama television series starring Michael Parks that aired on NBC. It was created by Denne Bart Petitclerc, and produced by MGM Television. "Then Came Bronson" began with a television film pilot that aired on NBC on March 24, 1969; the pilot was also released in Europe as a theatrical feature film. This was followed by a single season of 26 episodes airing between September 17, 1969 and April 1, 1970.
  Fact 1.0: Then Came Bronson is an American adventure/drama television series.
  Fact 1.1: Then Came Bronson stars Michael Parks.
  Fact 1.2: Then Came Bronson aired on NBC.
  Fact 1.3: Then Came Bronson was created by Denne Bart Petitclerc.
  Fact 1.4: Then Came Bronson was produced by MGM Television.
  Fact 1.5: Then Came Bronson began with a television film pilot.
  Fact 1.6: The Then Came Bronson pilot aired on NBC on March 24, 1969.
  Fact 1.7: The Then Came Bronson pilot was also released in Europe as a theatrical feature film.
  Fact 1.8: Then Came Bronson was followed by a single season of 26 episodes.
  Fact 1.9: The single season of Then Came Bronson aired between September 17, 1969 and April 1, 1970.
Sentence 2: The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
  Fact 2.0: The television industry developed in New York.
  Fact 2.1: The television industry is a significant employer in the city's economy.
  Fact 2.2: The three major American broadcast networks are all headquartered in New York.
  Fact 2.3: The three major American broadcast networks are ABC, CBS, and NBC.
  Fact 2.4: Many cable networks are based in New York City.
  Fact 2.5: Cable networks based in the city include MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central.
  Fact 2.6: The City of New York operates a public broadcast service, NYCTV.
  Fact 2.7: NYCTV has produced several original Emmy Award-winning shows.
  Fact 2.8: The Emmy Award-winning NYCTV shows cover music and culture in city neighborhoods and city government.

Retrieved items:
<item 1>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 1>

<item 2>
Sky UK
Sky UK Limited (formerly British Sky Broadcasting or BSkyB) is a British telecommunications company which serves the United Kingdom. Sky provides television and
broadband internet services and fixed line telephone services to consumers and businesses in the United Kingdom. It is the UK's largest pay-TV broadcaster with
11 million customers as of 2015. It was the UK's most popular digital TV service until it was overtaken by Freeview in April 2007. Its corporate headquarters
are based in Isleworth.
</item 2>

<item 3>
Then Came Bronson
Then Came Bronson is an American adventure/drama television series starring Michael Parks that aired on NBC. It was created by Denne Bart Petitclerc, and
produced by MGM Television. "Then Came Bronson" began with a television film pilot that aired on NBC on March 24, 1969; the pilot was also released in Europe as
a theatrical feature film. This was followed by a single season of 26 episodes airing between September 17, 1969 and April 1, 1970.
</item 3>

<item 4>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 4>

<item 5>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 5>

<item 6>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 6>

<item 7>
BBC Television
The domestic TV BBC television channels are broadcast without any commercial advertising and collectively they account for more than 30% of all UK viewing. The
services are funded by a television licence.
</item 7>

<item 8>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 8>

<item 9>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 9>

<item 10>
Sky UK
The service started on 1 September 1993 based on the idea from the then chief executive officer, Sam Chisholm and Rupert Murdoch, of converting the company
business strategy to an entirely fee-based concept. The new package included four channels formerly available free-to-air, broadcasting on Astra's satellites,
as well as introducing new channels. The service continued until the closure of BSkyB's analogue service on 27 September 2001, due to the launch and expansion
of the Sky Digital platform. Some of the channels did broadcast either in the clear or soft encrypted (whereby a Videocrypt decoder was required to decode,
without a subscription card) prior to their addition to the Sky Multichannels package. Within two months of the launch, BSkyB gained 400,000 new subscribers,
with the majority taking at least one premium channel as well, which helped BSkyB reach 3.5 million households by mid-1994. Michael Grade criticized the
operations in front of the Select Committee on National Heritage, mainly for the lack of original programming on many of the new channels.
</item 10>
=== END ITEM id=3a57fd13a3572e86 ===

=== ITEM id=2ca4c58a6956ae5d ===
Gold sentences and facts:
Sentence 0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 0.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 0.1: The founding was around an embarcadero.
  Fact 0.2: John Sutter, Sr. constructed that embarcadero a few years before the founding.
  Fact 0.3: The embarcadero was at the confluence of the American and Sacramento Rivers.
Sentence 1: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 1.0: Rumors of the discovery of gold were confirmed in March 1848 by Samuel Brannan.
  Fact 1.1: Samuel Brannan was a San Francisco newspaper publisher and merchant.
  Fact 1.2: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 1.3: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 1.4: Brannan shouted "Gold! Gold! Gold from the American River!"
Sentence 2: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 2.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 2.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 2.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 2.3: Rio Linda High School was formerly part of the Grant Unified School District.
Sentence 3: Area code 951 is a California telephone area code that was split from area code 909 on July 17, 2004. It covers western Riverside County, including, Beaumont, Corona, Canyon Lake, Riverside, Temescal Canyon, Woodcrest, Arlington, Mira Loma, Moreno Valley, Perris, Sun City, Lake Elsinore, Wildomar, Murrieta, Temecula, San Jacinto, Hemet, Lakeview, Nuevo, Norco, Banning, Eastvale, Quail Valley, and Idyllwild.
  Fact 3.0: Area code 951 is a California telephone area code.
  Fact 3.1: Area code 951 was split from area code 909 on July 17, 2004.
  Fact 3.2: Area code 951 covers western Riverside County.
  Fact 3.3: Area code 951 covers Beaumont, Corona, Canyon Lake, Riverside, Temescal Canyon, Woodcrest, Arlington, Mira Loma, Moreno Valley, Perris, Sun City, Lake Elsinore, Wildomar, Murrieta, Temecula, San Jacinto, Hemet, Lakeview, Nuevo, Norco, Banning, Eastvale, Quail Valley, and Idyllwild.

Retrieved items:
<item 1>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 1>

<item 2>
Spanish missions in California
The Spanish missions in California comprise a series of 21 religious outposts or missions established between 1769 and 1833 in today's U.S. State of California.
Founded by Catholic priests of the Franciscan order to evangelize the Native Americans, the missions led to the creation of the New Spain province of Alta
California and were part of the expansion of the Spanish Empire into the most northern and western parts of Spanish North America.
</item 2>

<item 3>
Gold Hill, North Carolina
Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River
and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
</item 3>

<item 4>
Howard Mill, California
Howard Mill (also, Howard Mill Station) is a former settlement in Lake County, California. It was located southwest of Three Crossing, at an elevation of 3514
feet (1071 m). Howard Mill still appeared on maps as of 1951.
</item 4>

<item 5>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 5>

<item 6>
Area code 951
Area code 951 is a California telephone area code that was split from area code 909 on July 17, 2004. It covers western Riverside County, including, Beaumont,
Corona, Canyon Lake, Riverside, Temescal Canyon, Woodcrest, Arlington, Mira Loma, Moreno Valley, Perris, Sun City, Lake Elsinore, Wildomar, Murrieta, Temecula,
San Jacinto, Hemet, Lakeview, Nuevo, Norco, Banning, Eastvale, Quail Valley, and Idyllwild.
</item 6>

<item 7>
Golden Valley, Nevada
Golden Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 1,556 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010, it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 7>

<item 8>
San Francisco Bay Area
The ``East Bay ''is the densest region of the Bay Area outside of San Francisco and includes cities and towns in Alameda and Contra Costa counties, centered
around Oakland. As one of the larger subregions, the East Bay includes a variety of enclaves, including the suburban Tri-Valley area and the highly urban
western part of the subregion that runs alongside the bay. The`` Peninsula'' subregion includes the cities and towns on the San Francisco Peninsula, excluding
the titular city of San Francisco. Its eastern half, which runs alongside the Bay, is highly populated while its less populated western coast traces the
coastline of the Pacific Ocean and is known for its open space and hiking trails. Roughly coinciding with the borders of San Mateo county, it also includes the
northwestern Santa Clara county cities of Palo Alto, Mountain View, and Los Altos. The ``South Bay ''includes all of the rest of the cities in Santa Clara
county, centered around San Jose, the largest city in Northern California. It is roughly synonymous with Silicon Valley due to its high concentration of tech
companies, although the industry also has a significant presence in the rest of the Bay Area.
</item 8>

<item 9>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 9>

<item 10>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 10>

<item 11>
Lemmon Valley, Nevada
Lemmon Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 5,040 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010 it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 11>

<item 12>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 12>

<item 13>
Gold Hill Township, Gallatin County, Illinois
Gold Hill Township is one of ten townships in Gallatin County, Illinois, USA. As of the 2010 census, its population was 1,708 and it contained 811 housing
units.
</item 13>

<item 14>
San Francisco Bay Area
The`` North Bay'' includes Marin, Sonoma, Napa, and Solano counties, and is the largest and least populated subregion. The western counties of Marin and Sonoma
are encased by the Pacific Ocean on the west and the bay on the east, and are characterized by its mountainous and woody terrain. Sonoma and Napa counties are
known internationally for their grape vineyards and wineries, and Solano county to the east, centered around Vallejo, is the fastest growing region in the Bay
Area.
</item 14>

<item 15>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 15>

<item 16>
Spring Mountain District AVA
The Spring Mountain District AVA is an American Viticultural Area located in the Napa Valley AVA in California. Spring Mountain District AVA was officially
established as an American Viticulture Area in 1993. Encompassed within its bounds are about , of which about are planted to vineyards. Given the small crop
yields on hillsides, the region represents less than 2% of Napa Valley wine. Currently the region has just over 30 winegrowers.
</item 16>

<item 17>
Upper Town, California
Upper Town is an unincorporated community in Mono County, California. It is located about northeast of Bridgeport, at an elevation of 8061 feet (2457 m).
</item 17>

<item 18>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 18>

<item 19>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 19>

<item 20>
Ramsey Crossing, California
Ramsey Crossing is an unincorporated community in Placer County, California. Ramsey Crossing is located in Long Canyon, north of Devil Peak. It lies at an
elevation of 3681 feet (1122 m).
</item 20>

<item 21>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 21>

<item 22>
Gold Creek, Idaho
Gold Creek is an unincorporated community in Shoshone County, Idaho, United States. Gold Creek is located on the St. Joe River southeast of Wallace.
</item 22>

<item 23>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 23>

<item 24>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 24>

<item 25>
Fair Oaks, California
Fair Oaks is bounded on the south side by the American River, and Rancho Cordova, on the north side by the city of Citrus Heights, on the west side by
Carmichael, and the east side by Orangevale and Folsom. Fair Oaks has a mix of suburban and semi-rural neighborhoods.
</item 25>

<item 26>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 26>

<item 27>
Black Hills Gold Rush
The Black Hills Gold Rush took place in Dakota Territory in the United States. It began in 1874 following the Custer Expedition and reached a peak in 1876-77.
</item 27>

<item 28>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 28>

<item 29>
Clements, California
Clements is an unincorporated community in San Joaquin County, California, United States. Clements is located on California State Route 12 and California State
Route 88 east-northeast of Lodi. Although it is unincorporated, Clements has a post office with ZIP code 95227.
</item 29>

<item 30>
Lime Kiln Valley AVA
The Lime Kiln Valley AVA is an American Viticultural Area located in the larger Cienega Valley AVA in San Benito County, California. This appellation spans and
was granted AVA status in 1982. The soil in the region is composed of foundations of limestone and dolomite with sandy, gravelly loam above. The area has a wide
diurnal temperature variation of up to , with daytime temperatures in to range during the summer growing seasons. The AVA is home to old vine Mourvedre
plantings.
</item 30>

<item 31>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 31>

<item 32>
Wheatland, California
Wheatland is the second-largest city by population in Yuba County, California, United States. The population was 3,456 at the 2010 census, up from 2,275 at the
2000 census. Wheatland is located southeast of Marysville.
</item 32>

<item 33>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 33>

<item 34>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 34>

<item 35>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 35>

<item 36>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 36>

<item 37>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 37>

<item 38>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 38>

<item 39>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 39>

<item 40>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 40>

<item 41>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 41>

<item 42>
Melbourne
The discovery of gold in Victoria in mid 1851 led to the Victorian gold rush, and Melbourne, which served as the major port and provided most services for the
region, experienced rapid growth. Within months, the city's population had increased by nearly three-quarters, from 25,000 to 40,000 inhabitants. Thereafter,
growth was exponential and by 1865, Melbourne had overtaken Sydney as Australia's most populous city. Additionally, Melbourne along with the Victorian regional
cities of Ballarat and Geelong became the wealthiest cities in the world during the Gold Rush era.
</item 42>

<item 43>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 43>

<item 44>
Fresno, California
The population of Fresno grew from a 1960 census population of 134,000 to a 2000 census population of 428,000. With a census - estimated 2017 population of
527,438, Fresno is the fifth-most populous city in California, the most populous city in the Central Valley, the most populous inland city in California, and
the 34th-most populous city in the nation.
</item 44>

<item 45>
El Granada, California
El Granada is a census-designated place (CDP) in the coastal area of northern San Mateo County, California, United States. The population was 5,467 at the 2010
census.
</item 45>

<item 46>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 46>

<item 47>
History of Sacramento, California
The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father,
John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
</item 47>

<item 48>
Area code 607
North American area code 607 is a state of New York telephone area code servicing parts of its Southern Tier (which borders Pennsylvania). It was split from
parts of area codes 315 and 716 in 1954. Initially, in the late 1940s, area codes with a middle digit of ``0 ''(x0x - xxx - xxxx) were assigned only to
jurisdictions covering an entire state. Along with 507 in Minnesota and 606 in Kentucky, 607 was among the first such area codes to be added to a jurisdiction.
</item 48>

<item 49>
San Diego
In May 1769, Gaspar de Portolà established the Fort Presidio of San Diego on a hill near the San Diego River. It was the first settlement by Europeans in what
is now the state of California. In July of the same year, Mission San Diego de Alcalá was founded by Franciscan friars under Junípero Serra. By 1797, the
mission boasted the largest native population in Alta California, with over 1,400 neophytes living in and around the mission proper. Mission San Diego was the
southern anchor in California of the historic mission trail El Camino Real. Both the Presidio and the Mission are National Historic Landmarks.
</item 49>

<item 50>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 50>
=== END ITEM id=2ca4c58a6956ae5d ===

=== ITEM id=875c369fdbde0144 ===
Gold sentences and facts:
Sentence 0: On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise of the UN".
  Fact 0.0: On 27 June 1950, two days after the KPA invaded, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait.
  Fact 0.1: Truman dispatched the Seventh Fleet three months before the Chinese entered the war.
  Fact 0.2: Truman dispatched the Seventh Fleet to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC).
  Fact 0.3: On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea.
  Fact 0.4: Mao's intervention was conditioned on the People's Liberation Army's (PLA) Taiwan invasion force being reorganized into the PLA North East Frontier Force.
  Fact 0.5: China justified its entry into the war as a response to "American aggression in the guise of the UN".
Sentence 1: Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires. Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
  Fact 1.0: Trotsky believed that the revolution could only succeed in Russia as part of a world revolution.
  Fact 1.1: Others besides Trotsky believed that the revolution could only succeed in Russia as part of a world revolution.
  Fact 1.2: Lenin wrote extensively on the matter.
  Fact 1.3: Lenin famously declared that Imperialism was the highest stage of capitalism.
  Fact 1.4: After Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union.
  Fact 1.5: Stalin's policy created the model for subsequent inward-looking Stalinist states.
  Fact 1.6: Stalin purged the early Internationalist elements.
  Fact 1.7: The internationalist tendencies of the early revolution were abandoned.
  Fact 1.8: The internationalist tendencies returned in the framework of a client state in competition with the Americans during the Cold War.
  Fact 1.9: In the late 1950s, in the after-Stalin period called the "thaw", new political leader Nikita Khrushchev put even more pressure on Soviet-American relations.
  Fact 1.10: Khrushchev started a new wave of anti-imperialist propaganda.
  Fact 1.11: In his speech on the UN conference in 1960, Khrushchev announced the continuation of the war on imperialism.
  Fact 1.12: Khrushchev stated that soon the people of different countries will come together and overthrow their imperialist leaders.
  Fact 1.13: The Soviet Union declared itself anti-imperialist.
  Fact 1.14: Critics argue that the Soviet Union exhibited tendencies common to historic empires.
  Fact 1.15: Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states.
  Fact 1.16: It has been argued that the USSR practiced colonialism as did other imperial powers.
  Fact 1.17: It has been argued that the USSR was carrying on the old Russian tradition of expansion and control.
  Fact 1.18: Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade.
  Fact 1.19: The ideas of imperialism were widely spread in action on the higher levels of government.
  Fact 1.20: Non-Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of Russian imperialism and colonialism.
Sentence 2: On 18 June 1948, the National Security Council issued Directive 10/2 calling for covert action against the USSR, and granting the authority to carry out covert operations against "hostile foreign states or groups" that could, if needed, be denied by the U.S. government. To this end, the Office of Policy Coordination was created inside the new CIA. The OPC was quite unique; Frank Wisner, the head of the OPC, answered not to the CIA Director, but to the secretaries of defense, state, and the NSC, and the OPC's actions were a secret even from the head of the CIA. Most CIA stations had two station chiefs, one working for the OSO, and one working for the OPC.
  Fact 2.0: On 18 June 1948, the National Security Council issued Directive 10/2.
  Fact 2.1: Directive 10/2 called for covert action against the USSR.
  Fact 2.2: Directive 10/2 granted authority to carry out covert operations against "hostile foreign states or groups" that could, if needed, be denied by the U.S. government.
  Fact 2.3: The Office of Policy Coordination (OPC) was created inside the new CIA to carry out this authority.
  Fact 2.4: Frank Wisner was the head of the OPC.
  Fact 2.5: Frank Wisner answered not to the CIA Director but to the secretaries of defense, state, and the NSC.
  Fact 2.6: The OPC's actions were a secret even from the head of the CIA.
  Fact 2.7: The OPC was quite unique.
  Fact 2.8: Most CIA stations had two station chiefs.
  Fact 2.9: One of those station chiefs worked for the OSO.
  Fact 2.10: The other station chief worked for the OPC.

Retrieved items:
<item 1>
Korean War
On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet
to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with
the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan
invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise
of the UN".
</item 1>

<item 2>
Korean War
In contrast, the ROK Army defenders were relatively unprepared and ill-equipped. In South to the Naktong, North to the Yalu (1961), R.E. Appleman reports the
ROK forces' low combat readiness as of 25 June 1950. The ROK Army had 98,000 soldiers (65,000 combat, 33,000 support), no tanks (they had been requested from
the U.S. military, but requests were denied), and a 22-piece air force comprising 12 liaison-type and 10 AT6 advanced-trainer airplanes. There were no large
foreign military garrisons in Korea at the time of the invasion, but there were large U.S. garrisons and air forces in Japan.
</item 2>

<item 3>
Australia in the Korean War
The Liberal government of Australia, led by Prime Minister Robert Menzies, immediately responded to the UN resolution by offering military assistance. 17,000
Australians served in the Korean War between 1950 and 1953, and they suffered 339 dead, and 1200 wounded.
</item 3>

<item 4>
Korean War
In April 1950, Stalin gave Kim permission to invade the South under the condition that Mao would agree to send reinforcements if they became needed. Stalin made
it clear that Soviet forces would not openly engage in combat, to avoid a direct war with the Americans. Kim met with Mao in May 1950. Mao was concerned that
the Americans would intervene but agreed to support the North Korean invasion. China desperately needed the economic and military aid promised by the Soviets.
At that time, the Chinese were in the process of demobilizing half of the PLA's 5.6 million soldiers. However, Mao sent more ethnic Korean PLA veterans to Korea
and promised to move an army closer to the Korean border. Once Mao's commitment was secured, preparations for war accelerated.
</item 4>

<item 5>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 5>

<item 6>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 6>

<item 7>
Korean War
The Chinese intervention in late October 1950 bolstered the Korean People's Air Force (KPAF) of North Korea with the MiG-15, one of the world's most advanced
jet fighters. The fast, heavily armed MiG outflew first-generation UN jets such as the F-80 (United States Air Force) and Gloster Meteors (Royal Australian Air
Force), posing a real threat to B-29 Superfortress bombers even under fighter escort. Fearful of confronting the United States directly, the Soviet Union denied
involvement of their personnel in anything other than an advisory role, but air combat quickly resulted in Soviet pilots dropping their code signals and
speaking over the wireless in Russian. This known direct Soviet participation was a casus belli that the UN Command deliberately overlooked, lest the war for
the Korean peninsula expand to include the Soviet Union, and potentially escalate into atomic warfare.
</item 7>

<item 8>
Korean War
Korea was ruled by Imperial Japan from 1910 until the closing days of World War II. In August 1945, the Soviet Union declared war on Imperial Japan, as a result
of an agreement with the United States, and liberated Korea north of the 38th parallel. U.S. forces subsequently moved into the south. By 1948, as a product of
the Cold War between the Soviet Union and the United States, Korea was split into two regions, with separate governments. Both claimed to be the legitimate
government of all of Korea, and neither accepted the border as permanent. The conflict escalated into open warfare when North Korean forces -- supported by the
Soviet Union and China -- moved into the south on 25 June 1950. On 27 June, the United Nations Security Council authorized the formation and dispatch of UN
forces to Korea to repel what was recognized as a North Korean invasion. Twenty - one countries of the United Nations eventually contributed to the UN force,
with the United States providing 88% of the UN's military personnel.
</item 8>

<item 9>
Modern history
A series of international crises strained the League to its limits, the earliest being the invasion of Manchuria by Japan and the Abyssinian crisis of 1935/36
in which Italy invaded Abyssinia, one of the only free African nations at that time. The League tried to enforce economic sanctions upon Italy, but to no avail.
The incident highlighted French and British weakness, exemplified by their reluctance to alienate Italy and lose her as their ally. The limited actions taken by
the Western powers pushed Mussolini's Italy towards alliance with Hitler's Germany anyway. The Abyssinian war showed Hitler how weak the League was and
encouraged the remilitarization of the Rhineland in flagrant disregard of the Treaty of Versailles. This was the first in a series of provocative acts
culminating in the invasion of Poland in September 1939 and the beginning of the Second World War.
</item 9>

<item 10>
Korean War
After these reversals of fortune, which saw Seoul change hands four times, the last two years of fighting became a war of attrition, with the front line close
to the 38th parallel. The war in the air, however, was never a stalemate. North Korea was subject to a massive bombing campaign. Jet fighters confronted each
other in air - to - air combat for the first time in history, and Soviet pilots covertly flew in defense of their communist allies.
</item 10>

<item 11>
Molotov–Ribbentrop Pact
By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to
central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states
would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could
justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition
of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled,
while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political
agreement.
</item 11>

<item 12>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 12>

<item 13>
Korean War
On 25 June 1950, the United Nations Security Council unanimously condemned the North Korean invasion of the Republic of Korea, with UN Security Council
Resolution 82. The Soviet Union, a veto-wielding power, had boycotted the Council meetings since January 1950, protesting that the Republic of China (Taiwan),
not the People's Republic of China, held a permanent seat in the UN Security Council. After debating the matter, the Security Council, on 27 June 1950,
published Resolution 83 recommending member states provide military assistance to the Republic of Korea. On 27 June President Truman ordered U.S. air and sea
forces to help the South Korean regime. On 4 July the Soviet Deputy Foreign Minister accused the United States of starting armed intervention on behalf of South
Korea.
</item 13>

<item 14>
Great power
When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since
1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the
United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred
as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as
the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along
with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
</item 14>

<item 15>
Korean War
With the end of the war with Japan, the Chinese Civil War resumed between the Chinese Communists and the Chinese Nationalists. While the Communists were
struggling for supremacy in Manchuria, they were supported by the North Korean government with matériel and manpower. According to Chinese sources, the North
Koreans donated 2,000 railway cars worth of matériel while thousands of Koreans served in the Chinese People's Liberation Army (PLA) during the war. North Korea
also provided the Chinese Communists in Manchuria with a safe refuge for non-combatants and communications with the rest of China.
</item 15>

<item 16>
Imperialism
During the First Sino-Japanese War in 1894, Japan absorbed Taiwan. As a result of the Russo-Japanese War in 1905, Japan took part of Sakhalin Island from
Russia. Korea was annexed in 1910. During World War I, Japan took German-leased territories in China’s Shandong Province, as well as the Mariana, Caroline, and
Marshall Islands. In 1918, Japan occupied parts of far eastern Russia and parts of eastern Siberia as a participant in the Siberian Intervention. In 1931 Japan
conquered Manchuria from China. During the Second Sino-Japanese War in 1937, Japan's military invaded central China and by the end of the Pacific War, Japan had
conquered much of the Far East, including Hong Kong, Vietnam, Cambodia, Myanmar, the Philippines, Indonesia, part of New Guinea and some islands of the Pacific
Ocean. Japan also invaded Thailand, pressuring the country into a Thai/Japanese alliance. Its colonial ambitions were ended by the victory of the United States
in the Second World War and the following treaties which remanded those territories to American administration or their original owners.
</item 16>

<item 17>
History of Korea
After the end of WWII in 1945, the Allies divided the country into a northern area, protected by the Soviets, and a southern area protected primarily by the
United States. In 1948, when the powers failed to agree on the formation of a single government, this partition became the modern states of North and South
Korea. The peninsula was divided at the 38th Parallel: the ``Republic of Korea ''was created in the south, with the backing of the US and Western Europe, and
the`` Democratic People's Republic of Korea'' in the north, with the backing of the Soviets and the communist People's Republic of China. The new premier of
North Korea, Kim il - Sung launched the Korean War in 1950 in an attempt to reunify the country under Communist rule. After immense material and human
destruction, the conflict ended with a cease - fire in 1953. The two nations officially remain at war because a peace treaty was never signed. Both states were
accepted into the United Nations in 1991.
</item 17>

<item 18>
Pacific War
In September 1940, Japan decided to cut China's only land line to the outside world by seizing Indochina, which was controlled at the time by Vichy France.
Japanese forces broke their agreement with the Vichy administration and fighting broke out, ending in a Japanese victory. On 27 September Japan signed a
military alliance with Germany and Italy, becoming one of the three Axis Powers. In practice, there was little coordination between Japan and Germany until
1944, by which time the U.S. was deciphering their secret diplomatic correspondence.
</item 18>

<item 19>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 19>

<item 20>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 20>
=== END ITEM id=875c369fdbde0144 ===

=== ITEM id=6954e018e387e812 ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 0.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 0.3: Myanmar lies to the southeast of the Himalayas.
  Fact 0.4: To Myanmar's west is the Bay of Bengal.
  Fact 0.5: To Myanmar's south is the Andaman Sea.
  Fact 0.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: Vat Yotkeo was a temple in Laos which was built between during the rule of King Sai Setthathirat. It was destroyed in 1828 by the Thais, who burned and pillaged Vientiane following the defeat of the last king of the Vientiane dynasty of Lan Xang, Chao Anouvong.
  Fact 1.0: Vat Yotkeo was a temple in Laos.
  Fact 1.1: Vat Yotkeo was built during the rule of King Sai Setthathirat.
  Fact 1.2: Vat Yotkeo was destroyed in 1828 by the Thais.
  Fact 1.3: The Thais burned and pillaged Vientiane following the defeat of Chao Anouvong.
  Fact 1.4: Chao Anouvong was the last king of the Vientiane dynasty of Lan Xang.
Sentence 2: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 2.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 2.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 2.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 2.3: The Ottoman-Portuguese naval wars in the Indian Ocean occurred throughout the 16th century.
  Fact 2.4: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 2.5: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 2.6: The new coinage followed the Ottoman pattern.
  Fact 2.7: The new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 3: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 3.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 3.1: The dynasty defeated Siam in 1614.
  Fact 3.2: The dynasty restored a smaller, more manageable kingdom encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 3.3: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 3.4: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 3.5: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 3.6: The trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 3.7: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 3.8: From the 1720s onward, the kingdom was beset with a nagging rebellion in Lan Na.
  Fact 3.9: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 3.10: Hanthawaddy forces sacked Ava in 1752.
  Fact 3.11: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.

Retrieved items:
<item 1>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 1>

<item 2>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 2>

<item 3>
Mint (facility)
At about the same time, coins and mints appeared independently in China and spread to Korea and Japan. The manufacture of coins in the Roman Empire, dating from
about the 4th century BC, significantly influenced later development of coin minting in Europe.
</item 3>

<item 4>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 4>

<item 5>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 5>

<item 6>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 6>

<item 7>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 7>

<item 8>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 8>

<item 9>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 9>

<item 10>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 10>

<item 11>
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 11>

<item 12>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 12>

<item 13>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 13>

<item 14>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 14>

<item 15>
Myanmar
The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper
Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well
into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly
reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s
onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the
Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
</item 15>

<item 16>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 16>

<item 17>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 17>

<item 18>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 18>

<item 19>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 19>

<item 20>
Vat Yotkeo
Vat Yotkeo was a temple in Laos which was built between during the rule of King Sai Setthathirat. It was destroyed in 1828 by the Thais, who burned and pillaged
Vientiane following the defeat of the last king of the Vientiane dynasty of Lan Xang, Chao Anouvong.
</item 20>
=== END ITEM id=6954e018e387e812 ===
