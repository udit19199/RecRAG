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

=== ITEM id=2c4186aac4630fd1 ===
Gold sentences and facts:
Sentence 0: Venice Italian: Venezia Comune Comune di Venezia A collage of Venice: at the top left is the Piazza San Marco, followed by a view of the city, then the Grand Canal, and (smaller) the interior of La Fenice and, finally, the Island of San Giorgio Maggiore. Flag Venice Location of Venice in Veneto Venice Venice (Italy) Venice Venice (Europe) Show map of Veneto Show map of Italy Show map of Europe Show all Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Country Italy Region Veneto Metropolitan city Venice (VE) Frazioni Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca, Lido, Zelarino Government Mayor Luigi Brugnaro (independent) Area Total 414.57 km (160.07 sq mi) Elevation 1 m (3 ft) Population (2018) Total 260,897 Density 630 / km (1,600 / sq mi) Demonym (s) (it) Veneziano, pl. Veneziani (en) Venetian, pl. Venetians Time zone UTC + 1 (CET) Summer (DST) UTC + 2 (CEST) Postal code 30100 Dialing code 041 ISTAT code 027042 Patron saint St. Mark the Evangelist Saint day 25 April Website Official website
  Fact 0.0: Venice's official name in Italian is Comune di Venezia.
  Fact 0.1: The collage of Venice shows Piazza San Marco at the top left.
  Fact 0.2: The collage shows a view of the city after Piazza San Marco.
  Fact 0.3: The collage shows the Grand Canal.
  Fact 0.4: The collage shows the interior of La Fenice.
  Fact 0.5: The collage shows the Island of San Giorgio Maggiore.
  Fact 0.6: Venice is located in the region of Veneto.
  Fact 0.7: Venice is in the metropolitan city of Venice (VE).
  Fact 0.8: Venice's frazioni include Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca, Lido and Zelarino.
  Fact 0.9: Venice's mayor is Luigi Brugnaro, who is independent.
  Fact 0.10: Venice's total area is 414.57 km (160.07 sq mi).
  Fact 0.11: Venice's elevation is 1 m (3 ft).
  Fact 0.12: Venice's population in 2018 was 260,897.
  Fact 0.13: Venice's density is 630 per km (1,600 per sq mi).
  Fact 0.14: The Italian demonym for Venice is Veneziano, plural Veneziani.
  Fact 0.15: The English demonym for Venice is Venetian, plural Venetians.
  Fact 0.16: Venice is in the UTC+1 (CET) time zone.
  Fact 0.17: Venice observes summer daylight saving time of UTC+2 (CEST).
  Fact 0.18: Venice's postal code is 30100.
  Fact 0.19: Venice's dialing code is 041.
  Fact 0.20: Venice's ISTAT code is 027042.
  Fact 0.21: Venice's patron saint is St. Mark the Evangelist.
  Fact 0.22: Venice's saint day is 25 April.
  Fact 0.23: Venice has an official website.
Sentence 1: Venice (/ ˈvɛnɪs /, VEN - iss; Italian: Venezia (veˈnɛttsja) (listen); Venetian: Venesia, Venexia (veˈnɛsja)) is a city in northeastern Italy and the capital of the Veneto region. It is situated across a group of 118 small islands that are separated by canals and linked by 400 bridges. The islands are located in the shallow Venetian Lagoon, an enclosed bay that lies between the mouths of the Po and the Piave rivers (more exactly between the Brenta and the Sile). Parts of Venice are renowned for the beauty of their settings, their architecture, and artwork. The lagoon and a part of the city are listed as a UNESCO World Heritage Site.
  Fact 1.0: Venice is a city in northeastern Italy.
  Fact 1.1: Venice is the capital of the Veneto region.
  Fact 1.2: Venice's Italian name is Venezia.
  Fact 1.3: Venice's Venetian names are Venesia and Venexia.
  Fact 1.4: Venice is situated across a group of 118 small islands.
  Fact 1.5: The islands of Venice are separated by canals.
  Fact 1.6: The islands of Venice are linked by 400 bridges.
  Fact 1.7: The islands are located in the shallow Venetian Lagoon.
  Fact 1.8: The Venetian Lagoon is an enclosed bay.
  Fact 1.9: The Venetian Lagoon lies between the mouths of the Po and the Piave rivers.
  Fact 1.10: More exactly, the Venetian Lagoon lies between the Brenta and the Sile.
  Fact 1.11: Parts of Venice are renowned for the beauty of their settings.
  Fact 1.12: Parts of Venice are renowned for their architecture.
  Fact 1.13: Parts of Venice are renowned for their artwork.
  Fact 1.14: The Venetian lagoon is listed as a UNESCO World Heritage Site.
  Fact 1.15: A part of the city of Venice is listed as a UNESCO World Heritage Site.

Retrieved items:
<item 1>
Military history of Italy during World War II
On 10 June 1940, as the French government fled to Bordeaux during the German invasion, declaring Paris an open city, Mussolini felt the conflict would soon end
and declared war on Britain and France. As he said to the Army's Chief - of - Staff, Marshal Badoglio:
</item 1>

<item 2>
Languages of Italy
There are approximately 34 living spoken languages and related dialects in Italy, most of which are indigenous evolutions of Vulgar Latin, and thus are
classified as Romance languages. Although they are sometimes referred to as regional languages, there is no uniformity within any Italian region, and speakers
from one locale within a region are typically very aware of features that distinguish their local language from the speech of other places nearby. The official
and most widely spoken language is Italian, a descendant of Tuscan.
</item 2>

<item 3>
Melbourne
After a trend of declining population density since World War II, the city has seen increased density in the inner and western suburbs, aided in part by
Victorian Government planning, such as Postcode 3000 and Melbourne 2030 which have aimed to curtail urban sprawl. According to the Australian Bureau of
Statistics as of June 2013, inner city Melbourne had the highest population density with 12,400 people per km2. Surrounding inner city suburbs experienced an
increase in population density between 2012 and 2013; Carlton (9,000 people per km2) and Fitzroy (7,900).
</item 3>

<item 4>
Italian Eritrea
Benito Mussolini's rise to power in Italy in 1922 brought profound changes to the colonial government in Eritrea. After "il Duce" declared the birth of Italian
Empire in May 1936, Italian Eritrea (enlarged with northern Ethiopia's regions) and Italian Somaliland were merged with the just conquered Ethiopia in the new
Italian East Africa ("Africa Orientale Italiana") administrative territory. This Fascist period was characterized by imperial expansion in the name of a "new
Roman Empire".
</item 4>

<item 5>
New York City
The City of New York, often called New York City or simply New York, is the most populous city in the United States. With an estimated 2017 population of
8,622,698 distributed over a land area of about 302.6 square miles (784 km), New York City is also the most densely populated major city in the United States.
Located at the southern tip of the state of New York, the city is the center of the New York metropolitan area, the largest metropolitan area in the world by
urban landmass and one of the world's most populous metacities, with an estimated 20.3 million people in its 2017 Metropolitan Statistical Area and 23.7 million
residents in its Combined Statistical Area. A global power city, New York City has been described as the cultural, financial, and media capital of the world,
and exerts a significant impact upon commerce, entertainment, research, technology, education, politics, tourism, and sports. The city's fast pace defines the
term New York minute. Home to the headquarters of the United Nations, New York is an important center for international diplomacy.
</item 5>

<item 6>
Eritrea
In 1922, Benito Mussolini's rise to power in Italy brought profound changes to the colonial government in Italian Eritrea. After il Duce declared the birth of
the Italian Empire in May 1936, Italian Eritrea (enlarged with northern Ethiopia's regions) and Italian Somaliland were merged with the just conquered Ethiopia
in the new Italian East Africa (Africa Orientale Italiana) administrative territory. This Fascist period was characterized by imperial expansion in the name of
a "new Roman Empire". Eritrea was chosen by the Italian government to be the industrial center of Italian East Africa.
</item 6>

<item 7>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 7>

<item 8>
Ignazio Corrao
Ignazio Corrao (born 14 January 1984) is an Italian politician for the Five Star Movement and he is a member of the European Parliament since 2014.
</item 8>

<item 9>
Melbourne
The discovery of gold in Victoria in mid 1851 led to the Victorian gold rush, and Melbourne, which served as the major port and provided most services for the
region, experienced rapid growth. Within months, the city's population had increased by nearly three-quarters, from 25,000 to 40,000 inhabitants. Thereafter,
growth was exponential and by 1865, Melbourne had overtaken Sydney as Australia's most populous city. Additionally, Melbourne along with the Victorian regional
cities of Ballarat and Geelong became the wealthiest cities in the world during the Gold Rush era.
</item 9>

<item 10>
San Pietro a Ovile, Siena
San Pietro a Ovile is a medieval Roman Catholic church located in Via del Giglio in Siena, Region of Tuscany, Italy.
</item 10>

<item 11>
Mexico City
The city grew as the population did, coming up against the lake's waters. As the depth of the lake water fluctuated, Mexico City was subject to periodic
flooding. A major labor draft, the desagüe, compelled thousands of Indians over the colonial period to work on infrastructure to prevent flooding. Floods were
not only an inconvenience but also a health hazard, since during flood periods human waste polluted the city's streets. By draining the area, the mosquito
population dropped as did the frequency of the diseases they spread. However, draining the wetlands also changed the habitat for fish and birds and the areas
accessible for Indian cultivation close to the capital.
</item 11>

<item 12>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 12>

<item 13>
Mumbai
According to the 2011 census, the population of Mumbai city was 12,479,608. The population density is estimated to be about 20,482 persons per square kilometre.
The living space is 4.5 square metres per person. Mumbai Metropolitan Region was home to 20,748,395 people by 2011. Greater Mumbai, the area under the
administration of the MCGM, has a literacy rate of 94.7%, higher than the national average of 86.7%. The number of slum-dwellers is estimated to be 9 million,
up from 6 million in 2001; that is, 62% of all Mumbaikars live in informal slums.
</item 13>

<item 14>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 14>

<item 15>
Switzerland
Switzerland lies between latitudes 45° and 48° N, and longitudes 5° and 11° E. It contains three basic topographical areas: the Swiss Alps to the south, the
Swiss Plateau or Central Plateau, and the Jura mountains on the west. The Alps are a high mountain range running across the central-south of the country,
comprising about 60% of the country's total area. The majority of the Swiss population live in the Swiss Plateau. Among the high valleys of the Swiss Alps many
glaciers are found, totalling an area of 1,063 square kilometres (410 sq mi). From these originate the headwaters of several major rivers, such as the Rhine,
Inn, Ticino and Rhône, which flow in the four cardinal directions into the whole of Europe. The hydrographic network includes several of the largest bodies of
freshwater in Central and Western Europe, among which are included Lake Geneva (also called le Lac Léman in French), Lake Constance (known as Bodensee in
German) and Lake Maggiore. Switzerland has more than 1500 lakes, and contains 6% of Europe's stock of fresh water.
</item 15>

<item 16>
Rialto Bridge
The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting
the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and
is now a significant tourist attraction in the city.
</item 16>

<item 17>
Apulia
It is bordered by the other Italian regions of Molise to the north, Campania to the west, and Basilicata to the southwest. Across the Adriatic and Ionian Seas,
it faces Albania, Bosnia-Herzegovina, Croatia, Greece, and Montenegro. Its capital city is Bari.
</item 17>

<item 18>
Nanjing
According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010. The statistics in 2011 estimated the total
population to be 8.11 million. The birth rate was 8.86 percent and the death rate was 6.88 percent. The urban area had a population of 6.47 million people. The
sex ratio of the city population was 107.31 males to 100 females.
</item 18>

<item 19>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 19>

<item 20>
World population
In demographics, the world population is the total number of humans currently living. The world population was estimated to have reached 7.6 billion as of
December 2017. The United Nations estimates it will further increase to 11.8 billion by the year 2100.
</item 20>

<item 21>
New Zealand
The 2013 New Zealand census enumerated a resident population of 4,242,048, an increase of 5.3% over the 2006 figure. As of June 2019, the total population has
risen to an estimated 4,968,960. In 2018 the median age of the New Zealand population was 38.1 years.New Zealand is a predominantly urban country, with 73.0% of
the population living in the seventeen main urban areas (i.e. population 30,000 or greater) and 55.1% living in the four largest cities of Auckland,
Christchurch, Wellington, and Hamilton. New Zealand cities generally rank highly on international livability measures. For instance, in 2016 Auckland was ranked
the world's third most liveable city and Wellington the twelfth by the Mercer Quality of Living Survey.Life expectancy for New Zealanders in 2012 was 84 years
for females, and 80.2 years for males. Life expectancy at birth is forecast to increase from 80 years to 85 years in 2050 and infant mortality is expected to
decline.
</item 21>

<item 22>
Sergio Furlan
Sergio Furlan (born 29 February 1940) is an Italian former sailor who competed in the 1964 Summer Olympics. Aged 24, he represented Italy in the Mixed Three
Person Keelboat where his team placed 6th.
</item 22>

<item 23>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 23>

<item 24>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 24>

<item 25>
Nagasaki
On August 9, 1945 the population was estimated to be 263,000. As of 1 March 2017, the city had population of 425,723 and a population density of 1,000 persons
per km2.
</item 25>

<item 26>
Tolyatti
The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing
location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving
secretary of the Italian Communist Party).
</item 26>

<item 27>
Venice
Mestre, Marghera, Murano, Burano, Giudecca, Lido, Zelarino Government Mayor Luigi Brugnaro (independent) Area Total 414.57 km (160.07 sq mi) Elevation 1 m (3
ft) Population (2018) Total 260,897 Density 630 / km (1,600 / sq mi) Demonym (s) (it) Veneziano, pl. Veneziani (en) Venetian, pl. Venetians Time zone UTC + 1
(CET) Summer (DST) UTC + 2 (CEST) Postal code 30100 Dialing code 041 ISTAT code 027042 Patron saint St. Mark the Evangelist Saint day 25 April Website Official
website
</item 27>

<item 28>
Municipio XIX
The Municipio XIX was an administrative subdivision of the city of Rome. Following the administrative reform of 11 March 2013, it was suppressed and merged into
the new, and coextensive, Municipio XIV. Its territory is situated to the north-west part of the municipality of Rome.
</item 28>

<item 29>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 29>

<item 30>
2008 European Road Championships
The 2008 European Road Championships were held in Stresa, Pettenasco, Arona and Verbania, in the province of Novare and Verbano-Cusio-Ossola, Italy, between
July 3 and July 6, 2008. Regulated by the European Cycling Union. The event consisted of a road race and a time trial for men and women under 23 and juniors.
</item 30>

<item 31>
History of Rome
At the peak of Roman imperial power in the 2nd century, the population of the city numbered about a million people, a size that it never attained again until
its becoming the capital of the Republic of Italy in 1946; close to three percent of the population of the empire lived within its limits. Following the Crisis
of the Third Century and the transfer of the imperial capital to Constantinople in AD 330, Rome entered a period of gradual decline.
</item 31>

<item 32>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 32>

<item 33>
Sanpolino (Brescia Metro)
Sanpolino is a station of the Brescia Metro, in the city of Brescia in northern Italy. The station is located in the centre of Sanpolino, a densely populated
modern and innovative suburb of Brescia.
</item 33>

<item 34>
Jersey City, New Jersey
Jersey City is the second-most - populous city in the U.S. state of New Jersey, after Newark. It is the seat of Hudson County as well as the county's largest
city. As of 2016, the Census Bureau's Population Estimates Program calculated that Jersey City's population was 264,152, with the largest population increase of
any municipality in New Jersey since 2010, an increase of about 6.7% from the 2010 United States Census, when the city's population was at 247,597, ranking the
city the 77th - largest in the nation.
</item 34>

<item 35>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 35>

<item 36>
Ugo Cappellacci
Ugo Cappellacci, also known as The Auger ("it: Trivella)" (born 27 November 1960 in Cagliari, Italy) is an Italian Sardinian politician and member of the Forza
Italia (FI) political party. Cappellacci, a center-right, politician, was elected President of Sardinia in the 2009 regional election, held in February 2009,
with 51.9% of the vote, ousting the incumbent left-wing coalition led by Renato Soru, who garnered 42.89%. He took office as President on 27 February 2009. He
lost as incumbent to Francesco Pigliaru of the Democratic Party in the 2014 regional election.
</item 36>

<item 37>
New York City
In 2014, the city had an estimated population density of 27,858 people per square mile (10,756/km²), rendering it the most densely populated of all
municipalities housing over 100,000 residents in the United States; however, several small cities (of fewer than 100,000) in adjacent Hudson County, New Jersey
are more dense overall, as per the 2000 Census. Geographically co-extensive with New York County, the borough of Manhattan's population density of 71,672 people
per square mile (27,673/km²) makes it the highest of any county in the United States and higher than the density of any individual American city.
</item 37>

<item 38>
New York City
New York City is supplied with drinking water by the protected Catskill Mountains watershed. As a result of the watershed's integrity and undisturbed natural
water filtration system, New York is one of only four major cities in the United States the majority of whose drinking water is pure enough not to require
purification by water treatment plants. The Croton Watershed north of the city is undergoing construction of a US$3.2 billion water purification plant to
augment New York City's water supply by an estimated 290 million gallons daily, representing a greater than 20% addition to the city's current availability of
water. The ongoing expansion of New York City Water Tunnel No. 3, an integral part of the New York City water supply system, is the largest capital construction
project in the city's history.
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
Strasbourg
With a population of 768,868 in 2012, Strasbourg's metropolitan area (only the part of the metropolitan area on French territory) is the ninth largest in France
and home to 13% of the ACAL region's inhabitants. The transnational Eurodistrict Strasbourg-Ortenau had a population of 915,000 inhabitants in 2014.
</item 40>

<item 41>
Trevi Fountain
The Trevi Fountain () is a fountain in the Trevi district in Rome, Italy, designed by Italian architect Nicola Salvi and completed by Giuseppe Pannini and
several others. Standing high and wide, it is the largest Baroque fountain in the city and the most famous fountain in the world. The fountain has appeared in
several notable films, including "Roman Holiday", Federico Fellini's "La Dolce Vita", the eponymous "Three Coins in the Fountain", "The Lizzie McGuire Movie",
and "Sabrina Goes to Rome".
</item 41>

<item 42>
List of territorial entities where German is an official language
Country Population 2014 / 2015 Speakers Notes (native) (second) Germany 81,083,600 74,430,000 (91.8%) 5,600,000 (6.9%) Sole nationwide official language Belgium
11,245,629 73,000 (0.6%) 2,472,746 (22%) De jure nationwide co-official language (majority language only in German speaking community) Austria 8,602,112
7,999,964 (93%) 516,000 (6%) De jure sole nationwide official language Switzerland 8,256,000 5,329,393 (64.6%) 395,000 (5%) Co-official language at federal
level; de jure sole official language in 17, co-official in 4 cantons (out of 26) Luxembourg 562,958 11,000 (2%) 380,000 (67.5%) De jure nationwide co-official
language Liechtenstein 37,370 32,075 (85.8%) 5,200 (13.
</item 42>

<item 43>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 43>

<item 44>
New Haven, Connecticut
The U.S. Census Bureau reports a 2010 population of 129,779, with 47,094 households and 25,854 families within the city of New Haven. The population density is
6,859.8 people per square mile (2,648.6/km²). There are 52,941 housing units at an average density of 2,808.5 per square mile (1,084.4/km²). The racial makeup
of the city is 42.6% White, 35.4% African American, 0.5% Native American, 4.6% Asian, 0.1% Pacific Islander, 12.9% from other races, and 3.9% from two or more
races. Hispanic or Latino residents of any race were 27.4% of the population. Non-Hispanic Whites were 31.8% of the population in 2010, down from 69.6% in 1970.
The city's demography is shifting rapidly: New Haven has always been a city of immigrants and currently the Latino population is growing rapidly.
</item 44>

<item 45>
San Diego
0.5% Pacific Islander (0.2% Guamanian, 0.1% Samoan, 0.1% Native Hawaiian), 12.3% from other races, and 5.1% from two or more races. The ethnic makeup of the
city was 28.8% Hispanic or Latino (of any race); 24.9% of the total population were Mexican American, and 0.6% were Puerto Rican.
</item 45>

<item 46>
New York City
The City of New York, often called New York City (NYC) or simply New York, is the most populous city in the United States. With an estimated 2017 population of
8,622,698 distributed over a land area of about 302.6 square miles (784 km), New York City is also the most densely populated major city in the United States.
Located at the southern tip of the state of New York, the city is the center of the New York metropolitan area, the largest metropolitan area in the world by
urban landmass and one of the world's most populous megacities, with an estimated 20,320,876 people in its 2017 Metropolitan Statistical Area and 23,876,155
residents in its Combined Statistical Area. A global power city, New York City has been described as the cultural, financial, and media capital of the world,
and exerts a significant impact upon commerce, entertainment, research, technology, education, politics, tourism, and sports. The city's fast pace defines the
term New York minute. Home to the headquarters of the United Nations, New York is an important center for international diplomacy.
</item 46>

<item 47>
New Haven, Connecticut
New Haven's greatest culinary claim to fame may be its pizza, which has been claimed to be among the best in the country, or even in the world. New Haven-style
pizza, called "apizza" (pronounced ah-BEETS, [aˈpitts] in the original Italian dialect), made its debut at the iconic Frank Pepe Pizzeria Napoletana (known as
Pepe's) in 1925. Apizza is baked in coal- or wood-fired brick ovens, and is notable for its thin crust. Apizza may be red (with a tomato-based sauce) or white
(with a sauce of garlic and olive oil), and pies ordered "plain" are made without the otherwise customary mozzarella cheese (originally smoked mozzarella, known
as "scamorza" in Italian). A white clam pie is a well-known specialty of the restaurants on Wooster Street in the Little Italy section of New Haven, including
Pepe's and Sally's Apizza (which opened in 1938). Modern Apizza on State Street, which opened in 1934, is also well-known.
</item 47>

<item 48>
West Coast of the United States
As of the 2010 Census, the estimated population of the Census Bureau's Pacific Region was approximately 47.8 million (56.9 million if Nevada and Arizona are
included) -- about 15.3% (18.2% with Nevada and Arizona) of US population. The largest city on the west coast of the United States is Los Angeles.
</item 48>

<item 49>
2008 Sichuan earthquake
As a result of the magnitude 7.9 earthquake and the many strong aftershocks, many rivers became blocked by large landslides, which resulted in the formation of
"quake lakes" behind the blockages; these massive amounts of water were pooling up at a very high rate behind the natural landslide dams and it was feared that
the blockages would eventually crumble under the weight of the ever-increasing water mass, potentially endangering the lives of millions of people living
downstream. As of May 27, 2008, 34 lakes had formed due to earthquake debris blocking and damming rivers, and it was estimated that 28 of them were still of
potential danger to the local people. Entire villages had to be evacuated because of the resultant flooding.
</item 49>

<item 50>
The Bahamas
The Bahamas has an estimated population of 391,232, of which 25.9% are under 14, 67.2% 15 to 64 and 6.9% over 65. It has a population growth rate of 0.925%
(2010), with a birth rate of 17.81 / 1,000 population, death rate of 9.35 / 1,000, and net migration rate of − 2.13 migrant (s) / 1,000 population. The infant
mortality rate is 23.21 deaths / 1,000 live births. Residents have a life expectancy at birth of 69.87 years: 73.49 years for females, 66.32 years for males.
The total fertility rate is 2.0 children born / woman (2010).
</item 50>

<item 51>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 51>

<item 52>
Milan, New Orleans
Milan is a neighborhood of the city of New Orleans, Louisiana, U.S.A. A sub-district of the Central City/Garden District Area, its boundaries as defined by the
City Planning Commission are: South Claiborne Avenue to the north, Toledano Street and Louisiana Avenue to the east, St. Charles Avenue to the south, and
Napoleon Avenue to the west.
</item 52>

<item 53>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 53>

<item 54>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 54>

<item 55>
Switzerland
Lakes and glaciers cover about 6% of the national territory. The largest lake is Lake Geneva, in western Switzerland shared with France. The Rhône is both the
main source and outflow of Lake Geneva. Lake Constance is the second largest Swiss lake and, like the Lake Geneva, an intermediate step by the Rhine at the
border to Austria and Germany. While the Rhône flows into the Mediterranean Sea at the French Camarque region and the Rhine flows into the North Sea at
Rotterdam in the Netherlands, about 1000 km apart, both springs are only about 22 km apart from each other in the Swiss Alps.
</item 55>

<item 56>
Ethiopia
Ethiopia's population has grown from 33.5 million in 1983 to 87.9 million in 2014. The population was only about 9 million in the 19th century. The 2007
Population and Housing Census results show that the population of Ethiopia grew at an average annual rate of 2.6% between 1994 and 2007, down from 2.8% during
the period 1983–1994. Currently, the population growth rate is among the top ten countries in the world. The population is forecast to grow to over 210 million
by 2060, which would be an increase from 2011 estimates by a factor of about 2.5.
</item 56>

<item 57>
Venice
Venice (/ ˈvɛnɪs /, VEN - iss; Italian: Venezia (veˈnɛttsja) (listen); Venetian: Venesia, Venexia (veˈnɛsja)) is a city in northeastern Italy and the capital of
the Veneto region. It is situated across a group of 118 small islands that are separated by canals and linked by 400 bridges. The islands are located in the
shallow Venetian Lagoon, an enclosed bay that lies between the mouths of the Po and the Piave rivers (more exactly between the Brenta and the Sile). Parts of
Venice are renowned for the beauty of their settings, their architecture, and artwork. The lagoon and a part of the city are listed as a UNESCO World Heritage
Site.
</item 57>

<item 58>
Gallaratese
Gallaratese is a district ("quartiere") of Milan, Italy, part of the Zone 8 administrative division of the city. It is located about 7 km north-west of the city
centre. It borders on the "comune" of Pero to the north and on the districts of Trenno to the west and Lampugnano to the south; to the east, its ideal border is
the eponymous street, which in turn is named after Gallarate, the town it leads to.
</item 58>

<item 59>
Population density
Cities with high population densities are, by some, considered to be overpopulated, though this will depend on factors like quality of housing and
infrastructure and access to resources. Most of the most densely populated cities are in Southeast Asia, though Cairo and Lagos in Africa also fall into this
category.
</item 59>

<item 60>
Stadio Is Arenas
Stadio Comunale "Is Arenas" is a sports stadium in Quartu Sant'Elena, Sardinia, Italy. It is mostly used for football games and was the home venue of Serie A
club Cagliari Calcio for the 2012–13 season.
</item 60>

<item 61>
Villa Celiera
Villa Celiera is a "comune" and town in the province of Pescara in the Abruzzo region of Italy. It is located in the Gran Sasso e Monti della Laga National
Park. The economy is based on agriculture (potatoes, cereals) and animal husbandry. The town mayor is Domenico Vespa.
</item 61>

<item 62>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 62>

<item 63>
Pruno (Cilento)
Pruno is a forest in the Campania region of southern Italy. It is the largest woodlands of central Cilento region. The hamlets ("frazioni") with this name are
situated in the municipalities of Laurino, Valle dell'Angelo and Piaggine, and are considered a singular village.
</item 63>

<item 64>
San Diego
As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400
people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9
people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino,
2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai).
</item 64>

<item 65>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 65>

<item 66>
Mortara, Lombardy
Mortara is a town and "comune" in the region of Lombardy, Italy. It lies between the Agogna and Terdoppio rivers, in the historical district known as Lomellina,
a rice-growing agricultural center. It received the honorary title of city with a royal decree in 1706.
</item 66>

<item 67>
Fortore
The river rises from the slopes of Monte Altieri, which reaches above sea level. The Fortore, on the Adriatic side of the Apennines, collects the waters of four
small streams about from San Bartolomeo in Galdo. From there it runs in a northerly direction through a narrow and twisting valley between Daunian Mountains.
After , near Castelvetere in Val Fortore, it exits from the province of Benevento. In its lower course it forms the border between the provinces of Campobasso
and Foggia. The Fortore flows into the Adriatic Sea not far from Lake Lesina.
</item 67>

<item 68>
Jacksonville, Florida
Jacksonville is the largest city by population in the U.S. state of Florida, and the largest city by area in the contiguous United States. It is the county seat
of Duval County, with which the city government consolidated in 1968. Consolidation gave Jacksonville its great size and placed most of its metropolitan
population within the city limits; with an estimated population of 853,382 in 2014, it is the most populous city proper in Florida and the Southeast, and the
12th most populous in the United States. Jacksonville is the principal city in the Jacksonville metropolitan area, with a population of 1,345,596 in 2010.
</item 68>

<item 69>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 69>

<item 70>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 70>

<item 71>
Fresno, California
The population of Fresno grew from a 1960 census population of 134,000 to a 2000 census population of 428,000. With a census - estimated 2017 population of
527,438, Fresno is the fifth-most populous city in California, the most populous city in the Central Valley, the most populous inland city in California, and
the 34th-most populous city in the nation.
</item 71>

<item 72>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 72>

<item 73>
Gabriel Paletta
Born in Argentina to parents of Italian descent, Paletta represented his birth nation at the under-20 level, participating in the 2005 FIFA World Youth
Championship in the Netherlands. He started all seven matches as Argentina won the title. In 2014, Paletta was called up to the Italy national team and made his
debut in a friendly against Spain. He represented Italy at the FIFA World Cup later that year.
</item 73>

<item 74>
Battle of Aspromonte
The Battle of Aspromonte, also known as The Day of Aspromonte (in Italian: "La Giornata dell'Aspromonte"), was a battle that took place on 29 August 1862, and
was an inconclusive episode of the Italian unification process. The battle is named after the mountain Aspromonte in southern Italy, which is near the place
where the battle occurred. In the battle, the Royal Italian Army defeated Giuseppe Garibaldi's army of volunteers, who were marching from Sicily towards Rome,
with the intent of annexing it into the Kingdom of Italy. In the battle, which took place a few kilometers from Gambarie, Garibaldi was wounded and taken as
prisoner.
</item 74>

<item 75>
Vevay, Indiana
Vevay ( ) is a town located in Jefferson Township, Switzerland County, Indiana, United States, along the Ohio River. It is the county seat of Switzerland
County. The population was 1,683 at the 2010 census.
</item 75>

<item 76>
Bridge of Sighs
The Bridge of Sighs (Italian: Ponte dei Sospiri) is a bridge located in Venice, northern Italy. The enclosed bridge is made of white limestone, has windows with
stone bars, passes over the Rio di Palazzo, and connects the New Prison (Prigioni Nuove) to the interrogation rooms in the Doge's Palace. It was designed by
Antonio Contino (whose uncle Antonio da Ponte had designed the Rialto Bridge) and was built in 1600.
</item 76>

<item 77>
Switzerland
In 2012, resident foreigners made up 23.3% of the population. Most of these (64%) were from European Union or EFTA countries. Italians were the largest single
group of foreigners with 15.6% of total foreign population. They were closely followed by Germans (15.2%), immigrants from Portugal (12.7%), France (5.6%),
Serbia (5.3%), Turkey (3.8%), Spain (3.7%), and Austria (2%). Immigrants from Sri Lanka, most of them former Tamil refugees, were the largest group among people
of Asian origin (6.3%). Additionally, the figures from 2012 show that 34.7% of the permanent resident population aged 15 or over in Switzerland, i.e. 2,335,000
persons, had an immigrant background. A third of this population (853,000) held Swiss citizenship. Four fifths of persons with an immigration background were
themselves immigrants (first generation foreigners and native-born and naturalised Swiss citizens), whereas one fifth were born in Switzerland (second
generation foreigners and native-born and naturalised Swiss citizens).
</item 77>

<item 78>
Miami
The city proper is home to less than one-thirteenth of the population of South Florida. Miami is the 42nd-most populous city in the United States. The Miami
metropolitan area, which includes Miami-Dade, Broward and Palm Beach counties, had a combined population of more than 5.5 million people, ranked seventh largest
in the United States, and is the largest metropolitan area in the Southeastern United States. As of 2008[update], the United Nations estimates that the Miami
Urban Agglomeration is the 44th-largest in the world.
</item 78>

<item 79>
Israel
The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
</item 79>

<item 80>
Switzerland
Switzerland has four official languages: principally German (63.5% total population share, with foreign residents, in 2013); French (22.5%) in the west; and
Italian (8.1%) in the south. The fourth official language, Romansh (0.5%), is a Romance language spoken locally in the southeastern trilingual canton of
Graubünden, and is designated by Article 4 of the Federal Constitution as a national language along with German, French, and Italian, and in Article 70 as an
official language if the authorities communicate with persons who speak Romansh. However, federal laws and other official acts do not need to be decreed in
Romansh.
</item 80>

<item 81>
Venice
Venice Italian: Venezia Comune Comune di Venezia A collage of Venice: at the top left is the Piazza San Marco, followed by a view of the city, then the Grand
Canal, and (smaller) the interior of La Fenice and, finally, the Island of San Giorgio Maggiore. Flag Venice Location of Venice in Veneto Venice Venice (Italy)
Venice Venice (Europe) Show map of Veneto Show map of Italy Show map of Europe Show all Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N
12.33583 ° E ﻿ / 45.43750; 12.33583 Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Country Italy Region
Veneto Metropolitan city Venice (VE) Frazioni Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca,
</item 81>

<item 82>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 82>

<item 83>
World population
In demographics, the world population is the total number of humans currently living. The world population was estimated to have reached 7.6 billion as of
October 2017. The United Nations estimates it will further increase to 11.2 billion by the year 2100.
</item 83>

<item 84>
Panora, Iowa
As of the census of 2010, there were 1,124 people, 460 households, and 286 families residing in the city. The population density was 624.4 inhabitants per
square mile (241.1/km2). There were 522 housing units at an average density of 290.0 per square mile (112.0/km2). The racial makeup of the city was 98.5% White,
0.2% African American, 0.4% Asian, 0.1% from other races, and 0.9% from two or more races. Hispanic or Latino of any race were 1.4% of the population.
</item 84>

<item 85>
Locate Triulzi railway station
Locate Triulzi railway station is a railway station in Italy. Located on the Milan–Genoa railway, it serves the municipality of Locate di Triulzi.
</item 85>

<item 86>
Sea of Sardinia
The Sea of Sardinia is a body of water in the Mediterranean Sea between the Spanish archipelago of Balearic Islands and the Italian island of Sardinia.
</item 86>

<item 87>
Save Italy
Save Italy is the name of the economic recovery plan Italian Prime Minister Mario Monti. The package of fiscal adjustments is worth €30 billion ($40 billion)
over three years, and includes tax increases, pension cuts, stronger protection against tax evasion, and an increase in the retirement age. The reform package
is meant to reduce debt, balance the budget and increase investor confidence.
</item 87>

<item 88>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 88>

<item 89>
Valencia
The third largest city in Spain and the 24th most populous municipality in the European Union, Valencia has a population of 809,267 within its administrative
limits on a land area of 134.6 km2 (52 sq mi). The urban area of Valencia extending beyond the administrative city limits has a population of between 1,561,000
and 1,564,145. 1,705,742 or 2,300,000 or 2,516,818 people live in the Valencia metropolitan area. Between 2007 and 2008 there was a 14% increase in the foreign
born population with the largest numeric increases by country being from Bolivia, Romania and Italy.
</item 89>

<item 90>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 90>

<item 91>
Squinzano
Squinzano (Salentino: ) is a town and "comune" in the province of Lecce in the Apulia region of south-east Italy. It is the twelfth-most populous city in the
province of Lecce.
</item 91>

<item 92>
Forlanini (district of Milan)
Forlanini is a district ("quartiere") of Milan, Italy. It is part of the Zone 4 administrative division, located east of the city centre.
</item 92>

<item 93>
New York City
Throughout its history, the city has been a major port of entry for immigrants into the United States; more than 12 million European immigrants were received at
Ellis Island between 1892 and 1924. The term "melting pot" was first coined to describe densely populated immigrant neighborhoods on the Lower East Side. By
1900, Germans constituted the largest immigrant group, followed by the Irish, Jews, and Italians. In 1940, whites represented 92% of the city's population.
</item 93>

<item 94>
Naples, Florida
Naples is a city in Collier County, Florida, United States. As of 2015, the city's population was about 20,600. Naples is a principal city of the Naples - Marco
Island, Florida Metropolitan Statistical Area, which had a population of about 322,000 as of 2015. Naples is one of the wealthiest cities in the United States,
with the sixth highest per capita income in the country, and the second highest proportion of millionaires per capita in the US. Real estate is among the most
expensive in the country, with houses for sale in excess of $40 million.
</item 94>

<item 95>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 95>

<item 96>
A.C. Ponte San Pietro Isola S.S.D.
Associazione Calcio Ponte San Pietro Isola Società Sportiva Dilettantistica (usually referred to as Pontisola) is an Italian association football club located
in Ponte San Pietro and also representing the towns of Terno d'Isola and Chignolo d'Isola, Lombardy. The club currently plays in Serie D.
</item 96>

<item 97>
List of Italian musical terms used in English
Calando quietening Becoming softer and slower Crescendo growing Becoming louder Decrescendo shrinking Becoming softer Diminuendo dwindling Becoming softer Forte
strong Loud Fortissimo very strong Very loud Marcato marked A note played forcefully Mezzo forte half - strong Moderately loud Piano gentle Soft Pianissimo very
gentle Very soft Mezzo piano half - gentle Moderately soft Sforzando strained Sharply accented Stentato in the manner of Stentor Loud, boisterous Tremolo
trembling A rapid repetitive variation in the volume (or pitch) of a tone Messa di voce placing the voice A style of singing involving changing volume while
holding a single note
</item 97>

<item 98>
Dialect
The Sardinian language is considered to be its own Romance language family, separate not only from standard Italian but also the wider Italo-Dalmatian family,
and it includes the Campidanese Sardinian and Logudorese Sardinian variants. However, Gallurese, Sassarese, and Corsican are also spoken in Sardinia, and these
languages are considered closely related or derived from the Italian Tuscan language and thus are Italo-Dalmatian languages. Furthermore, the Gallo-Romance
language of Ligurian and the Catalan Algherese dialect are also spoken in Sardinia.
</item 98>

<item 99>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 99>

<item 100>
Munich
From only 24,000 inhabitants in 1700, the city population doubled about every 30 years. It was 100,000 in 1852, 250,000 in 1883 and 500,000 in 1901. Since then,
Munich has become Germany's third largest city. In 1933, 840,901 inhabitants were counted, and in 1957 over 1 million.
</item 100>
=== END ITEM id=2c4186aac4630fd1 ===

=== ITEM id=6abaa8593e0a9fa7 ===
Gold sentences and facts:
Sentence 0: A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger that has the cheese inside the meat patty instead of on top, resulting in a melted core of cheese within the patty. Two bars in Minneapolis claim to be the inventor of the burger, though other bars and restaurants have created their own interpretations on the style.
  Fact 0.0: A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger.
  Fact 0.1: A Juicy Lucy has the cheese inside the meat patty instead of on top.
  Fact 0.2: A Juicy Lucy results in a melted core of cheese within the patty.
  Fact 0.3: Two bars in Minneapolis claim to be the inventor of the burger.
  Fact 0.4: Other bars and restaurants have created their own interpretations of the Juicy Lucy style.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States.
  Fact 1.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 1.4: The Mississippi River rises in northern Minnesota.
  Fact 1.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.6: The Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces.
  Fact 1.7: The Mississippi's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.8: The Mississippi is the fourth-longest river in the world.
  Fact 1.9: The Mississippi is the fifteenth-largest river in the world by discharge.
  Fact 1.10: The Mississippi River either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the river's confluence with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 2.3: Minneapolis is abundantly rich in water.
  Fact 2.4: Minneapolis has 13 lakes.
  Fact 2.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.6: Minneapolis's many water features are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 2.7: Minneapolis was once the world's flour milling capital.
  Fact 2.8: Minneapolis was once a hub for timber.
  Fact 2.9: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 2.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.11: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.12: Minneapolis is an integral link to the global economy.
  Fact 2.13: Minneapolis is categorized as a global city.

Retrieved items:
<item 1>
Mississippi
Mississippi ( (listen)) is a state located in the southeastern region of the United States. Mississippi is the 32nd largest and 34th-most populous of the 50
United States. Mississippi is bordered to north by Tennessee, to the east by Alabama, to the south by the Gulf of Mexico, to the southwest by Louisiana, and to
the northwest by Arkansas.  Mississippi's western boundary is largely defined by the Mississippi River.  Jackson is both the state's capital and largest city.
Greater Jackson, with an estimated population of 580,166 in 2018, is the most populous metropolitan area in Mississippi and the 95th-most populous in the United
States.
</item 1>

<item 2>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 2>

<item 3>
Jucy Lucy
A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger that has the cheese inside the meat patty instead of on top, resulting in a melted core of cheese within the
patty. Two bars in Minneapolis claim to be the inventor of the burger, though other bars and restaurants have created their own interpretations on the style.
</item 3>

<item 4>
Mississippi River
The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system.
Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320
miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S.
states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the
world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas,
Mississippi, and Louisiana.
</item 4>

<item 5>
Gulf of Mexico
The Gulf of Mexico (Spanish: Golfo de México) is an ocean basin and a marginal sea of the Atlantic Ocean,  largely surrounded by the North American continent.
It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba.
The U.S. states of Texas, Louisiana, Mississippi, Alabama, and Florida border the Gulf on the north, which are often referred to as the "Third Coast", in
comparison with the U.S. Atlantic and Pacific coasts.
</item 5>

<item 6>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 6>

<item 7>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 7>

<item 8>
Mississippi River
The Mississippi River has the world's fourth - largest drainage basin (``watershed ''or`` catchment''). The basin covers more than 1,245,000 square miles
(3,220,000 km), including all or parts of 31 U.S. states and two Canadian provinces. The drainage basin empties into the Gulf of Mexico, part of the Atlantic
Ocean. The total catchment of the Mississippi River covers nearly 40% of the landmass of the continental United States. The highest point within the watershed
is also the highest point of the Rocky Mountains, Mount Elbert at 14,440 feet (4,400 m).
</item 8>

<item 9>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 9>

<item 10>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf of Mexico basin is roughly oval and is approximately 810
nautical miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida
Straits between the U.S. and Cuba, and with the Caribbean Sea (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and
Cuba. With the narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km
(615,000 sq mi). Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion
Imperial gallons, 660 quadrillion US gallons, 2.5 million km or 600,000 cu mi). The Gulf of Mexico is one of the most important offshore petroleum production
regions in the world, comprising one - sixth of the United States' total production.
</item 10>
=== END ITEM id=6abaa8593e0a9fa7 ===
