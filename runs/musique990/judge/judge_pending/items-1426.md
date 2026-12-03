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

This file has 1 items.

=== ITEM id=7ca6795db1a5b72b ===
Gold sentences and facts:
Sentence 0: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 0.0: Papa Roach is an American rock band.
  Fact 0.1: Papa Roach is from Vacaville, California.
  Fact 0.2: Papa Roach was formed in 1993.
  Fact 0.3: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix.
  Fact 0.4: The original lineup of Papa Roach included guitarist Jerry Horton.
  Fact 0.5: The original lineup of Papa Roach included drummer Dave Buckner.
  Fact 0.6: The original lineup of Papa Roach included bassist Will James.
  Fact 0.7: The original lineup of Papa Roach included trombonist Ben Luther.
Sentence 1: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 1.0: The city had a population of 1,307,402 at the 2010 census.
  Fact 1.1: The city covers a land area of 372.1 square miles (963.7 km2).
  Fact 1.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 1.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 1.4: The urban area of San Diego is the third-largest urban area in California.
  Fact 1.5: The San Diego urban area ranks third in the state, after the Los Angeles and San Francisco metropolitan areas.
  Fact 1.6: The Los Angeles and San Francisco metropolitan areas, along with the Riverside–San Bernardino area, form metropolitan areas in California larger than the San Diego metropolitan area.
  Fact 1.7: The San Diego metropolitan area had a total population of 3,095,313 at the 2010 census.
Sentence 2: "Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in 2005. A "clean" remix of the song called "Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix)" was featured in "Gran Turismo 4"; it was a bit faster, had the heavily distorted guitars toned down, and had a backing whisper of the words "getting away" instead of "..with murder".
  Fact 2.0: 'Getting Away with Murder' is the first single from Papa Roach's third album.
  Fact 2.1: Papa Roach's third album is titled 'Getting Away with Murder'.
  Fact 2.2: The song 'Getting Away with Murder' shows the band's new sound.
  Fact 2.3: The song is hard rock instead of the band's previous nu metal sound.
  Fact 2.4: The song features no rapping at all.
  Fact 2.5: Rapping was used in Papa Roach's previous singles.
  Fact 2.6: The video for 'Getting Away with Murder' is performance-based.
  Fact 2.7: The video shows the band playing in a Stock Exchange Hall.
  Fact 2.8: The video includes references filled with fans.
  Fact 2.9: The video includes sexual imagery.
  Fact 2.10: Jacoby Shaddix, the band's lead singer, described the video as 'stocks and bondage' in an MTV2 interview.
  Fact 2.11: The video was directed by Motion Theory.
  Fact 2.12: 'Getting Away with Murder' is the former theme song for 'WWE Tough Enough'.
  Fact 2.13: 'Getting Away with Murder' was featured in the 2004 video game (title omitted in the source).
  Fact 2.14: 'Getting Away with Murder' was featured in the video game 'MX vs. ATV Unleashed' in 2005.
  Fact 2.15: A 'clean' remix called 'Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix)' was featured in 'Gran Turismo 4'.
  Fact 2.16: The Gran Turismo 4 remix was a bit faster than the original.
  Fact 2.17: The Gran Turismo 4 remix had the heavily distorted guitars toned down.
  Fact 2.18: The Gran Turismo 4 remix had a backing whisper of the words 'getting away' instead of '..with murder'.
Sentence 3: Veoh is an Internet television company based in San Diego, California. It allows users to find and watch major studio content, independent productions and user-generated material. The company is a subsidiary of Israeli start-up Qlipso.
  Fact 3.0: Veoh is an Internet television company.
  Fact 3.1: Veoh is based in San Diego, California.
  Fact 3.2: Veoh allows users to find and watch major studio content.
  Fact 3.3: Veoh allows users to find and watch independent productions.
  Fact 3.4: Veoh allows users to find and watch user-generated material.
  Fact 3.5: Veoh is a subsidiary of Israeli start-up Qlipso.

Retrieved items:
<item 1>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 1>

<item 2>
Getting Away with Murder (song)
ATV Unleashed" in 2005. A "clean" remix of the song called "Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix)" was featured in "Gran Turismo 4"; it was a
bit faster, had the heavily distorted guitars toned down, and had a backing whisper of the words "getting away" instead of "..with murder".
</item 2>

<item 3>
Conrad Ricamora
Conrad Wayne Ricamora (born February 17, 1979) is an American actor and singer, best known for his portrayal of Oliver Hampton on ABC's legal drama series How
to Get Away with Murder.
</item 3>

<item 4>
Oklahoma City
Oklahoma City is the capital and largest city of the state of Oklahoma. The county seat of Oklahoma County, the city ranks 27th among United States cities in
population. The population grew following the 2010 Census, with the population estimated to have increased to 620,602 as of July 2014. As of 2014, the Oklahoma
City metropolitan area had a population of 1,322,429, and the Oklahoma City-Shawnee Combined Statistical Area had a population of 1,459,758 (Chamber of
Commerce) residents, making it Oklahoma's largest metropolitan area. Oklahoma City's city limits extend into Canadian, Cleveland, and Pottawatomie counties,
though much of those areas outside of the core Oklahoma County area are suburban or rural (watershed). The city ranks as the eighth-largest city in the United
States by land area (including consolidated city-counties; it is the largest city in the United States by land area whose government is not consolidated with
that of a county or borough).
</item 4>

<item 5>
Miami
The city proper is home to less than one-thirteenth of the population of South Florida. Miami is the 42nd-most populous city in the United States. The Miami
metropolitan area, which includes Miami-Dade, Broward and Palm Beach counties, had a combined population of more than 5.5 million people, ranked seventh largest
in the United States, and is the largest metropolitan area in the Southeastern United States. As of 2008[update], the United Nations estimates that the Miami
Urban Agglomeration is the 44th-largest in the world.
</item 5>

<item 6>
Getting Away with Murder (web series)
Getting Away with Murder is an American television and web series, which airs on the IFC in the United States.
</item 6>

<item 7>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 7>

<item 8>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 8>

<item 9>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 9>

<item 10>
Houston
In 2008, Houston received top ranking on Kiplinger's Personal Finance Best Cities of 2008 list, which ranks cities on their local economy, employment
opportunities, reasonable living costs, and quality of life. The city ranked fourth for highest increase in the local technological innovation over the
preceding 15 years, according to Forbes magazine. In the same year, the city ranked second on the annual Fortune 500 list of company headquarters, first for
Forbes magazine's Best Cities for College Graduates, and first on their list of Best Cities to Buy a Home. In 2010, the city was rated the best city for
shopping, according to Forbes.
</item 10>

<item 11>
Washington University in St. Louis
In the 2015 US News & World Report America's Best Graduate Schools, the law school is ranked 18th nationally, out of over 180 law schools. In particular, its
Clinical Education Program is currently ranked 4th in the nation. This year, the median score placed the average student in the 96th percentile of test takers.
The law school offers a full-time day program, beginning in August, for the J.D. degree. The law school is located in a state-of-the-art building,
Anheuser-Busch Hall (opened in 1997). The building combines traditional architecture, a five-story open-stacks library, an integration of indoor and outdoor
spaces, and the latest wireless and other technologies. National Jurist ranked Washington University 4th among the "25 Most Wired Law Schools."
</item 11>

<item 12>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 12>

<item 13>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 13>

<item 14>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 14>

<item 15>
Weber City, Virginia
Weber City is an incorporated town in Scott County, Virginia, United States. The population was 1,327 at the 2010 census. It is part of the Kingsport–Bristol
(TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as
the "Tri-Cities" region.
</item 15>

<item 16>
Oklahoma City
While not in Oklahoma City proper, other large employers within the MSA region include: Tinker Air Force Base (27,000); University of Oklahoma (11,900);
University of Central Oklahoma (2,900); and Norman Regional Hospital (2,800).
</item 16>

<item 17>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 17>

<item 18>
Hank Voight
In ``Start Digging '', Hank is offered a meritorious promotion to Lieutenant by Commander Emma Crowley (Barbara Eve Harris) and the CPD brass as part of the new
Chicago Police Superintendent's reorganization of the department that includes getting officers like him off the streets. However, before Hank could either
accept or decline the promotion, his son Justin was assaulted and later died of his injuries, causing Hank to go on a revenge mission using whatever means
necessary to find Justin's murderer. He takes the murderer to the silos, he makes him dig a hole and then kills him.
</item 18>

<item 19>
Zach McGowan
Zachary Brendan McGowan (born May 5, 1980) is an American film and television actor and voice - over artist. He is known for his roles in television series
Shameless as Jody, Agents of S.H.I.E.L.D. as Anton Ivanov / The Superior, Black Sails as Charles Vane, and The 100 as Roan. Other highlights include parts in
the films Terminator Salvation, The Hunt for Eagle One, and the sequel The Hunt for Eagle One: Crash Point. He guest - starred in the television series Numbers,
CSI: Miami, and Cold Case, with voice - over work for the Scream Awards, Animal Planet and the video games Tom Clancy's Ghost Recon: Future Soldier, Resident
Evil: Operation Raccoon City, and Iron Man.
</item 19>

<item 20>
Miami
Miami is a major television production center, and the most important city in the U.S. for Spanish language media. Univisión, Telemundo and UniMÁS have their
headquarters in Miami, along with their production studios. The Telemundo Television Studios produces much of the original programming for Telemundo, such as
their telenovelas and talk shows. In 2011, 85% of Telemundo's original programming was filmed in Miami. Miami is also a major music recording center, with the
Sony Music Latin and Universal Music Latin Entertainment headquarters in the city, along with many other smaller record labels. The city also attracts many
artists for music video and film shootings.
</item 20>

<item 21>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 21>

<item 22>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 22>

<item 23>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 23>

<item 24>
Karla Souza
Karla Olivares Souza (born December 11, 1985) is a Mexican actress. She is best known for her role as Laurel Castillo on the ABC legal drama series, How to Get
Away with Murder.
</item 24>

<item 25>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 25>

<item 26>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 26>

<item 27>
Oklahoma City
Oklahoma City is the principal city of the eight-county Oklahoma City Metropolitan Statistical Area in Central Oklahoma and is the state's largest urbanized
area. Based on population rank, the metropolitan area was the 42nd largest in the nation as of 2012.
</item 27>

<item 28>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 28>

<item 29>
Veoh
Veoh is an Internet television company based in San Diego, California. It allows users to find and watch major studio content, independent productions and
user-generated material. The company is a subsidiary of Israeli start-up Qlipso.
</item 29>

<item 30>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 30>

<item 31>
Melbourne
Some of Australia's most prominent and well known schools are based in Melbourne. Of the top twenty high schools in Australia according to the Better Education
ranking, six are located in Melbourne. There has also been a rapid increase in the number of International students studying in the city. Furthermore, Melbourne
was ranked the world's fourth top university city in 2008 after London, Boston and Tokyo in a poll commissioned by the Royal Melbourne Institute of Technology.
Melbourne is the home of seven public universities: the University of Melbourne, Monash University, Royal Melbourne Institute of Technology (RMIT University),
Deakin University, La Trobe University, Swinburne University of Technology and Victoria University.
</item 31>

<item 32>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 32>

<item 33>
Brigham Young University
In 2009, the university's Marriott School of Management received a No. 5 ranking by BusinessWeek for its undergraduate programs, and its MBA program was ranked
by several sources: No. 22 ranking by BusinessWeek, No. 16 by Forbes, and No. 29 by U.S. News & World Report. Among regional schools the MBA program was ranked
No. 1 by The Wall Street Journal's most recent ranking (2007), and it was ranked No. 92 among business schools worldwide in 2009 by Financial Times. For 2009,
the university's School of Accountancy, which is housed within the Marriott School, received two No. 3 rankings for its undergraduate program—one by Public
Accounting Report and the other by U.S. News & World Report. The same two reporting agencies also ranked the school's MAcc program No. 3 and No. 8 in the
nation, respectively. In 2010, an article in the Wall Street Journal listing institutions whose graduates were the top-rated by recruiters ranked BYU No. 11.
Using 2010 fiscal year data, the Association of University Technology Managers ranked BYU No.
</item 33>

<item 34>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 34>

<item 35>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 35>

<item 36>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 36>

<item 37>
Getting Away with Murder (song)
"Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the
sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's
previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery
which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song
is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in
2005.
</item 37>

<item 38>
New Haven, Connecticut
New Haven's economy originally was based in manufacturing, but the postwar period brought rapid industrial decline; the entire Northeast was affected, and
medium-sized cities with large working-class populations, like New Haven, were hit particularly hard. Simultaneously, the growth and expansion of Yale
University further affected the economic shift. Today, over half (56%) of the city's economy is now made up of services, in particular education and health
care; Yale is the city's largest employer, followed by Yale – New Haven Hospital. Other large employers include St. Raphael Hospital, Smilow Cancer Hospital,
Southern Connecticut State University, Assa Abloy Manufacturing, the Knights of Columbus headquarters, Higher One, Alexion Pharmaceuticals, Covidien and United
Illuminating. Yale and Yale-New Haven are also among the largest employers in the state, and provide more $100,000+-salaried positions than any other employer
in Connecticut.[citation needed]
</item 38>

<item 39>
WRVF
WRVF (101.5 FM, "101.5 The River") is an American adult contemporary music formatted radio station in Toledo, Ohio, owned by iHeartMedia, Inc. (formerly Clear
Channel Communications). The station boasts a signal that covers most of northwestern Ohio and southeastern Michigan and can be heard well in parts of the
Detroit area. The station is audible as far north as Sterling Heights, Michigan, as far east as Sandusky, Ohio, westward almost to the Indiana state line, and
almost as far south as Lima, Ohio. The 101.5 frequency has featured some form of soft music format for decades, evolving from easy listening into mainstream AC.
</item 39>

<item 40>
The Haves and the Have Nots (TV series)
The Haves and the Have Nots Genre Soap opera Crime thriller Created by Tyler Perry Written by Tyler Perry Directed by Tyler Perry Starring Tika Sumpter Crystal
Fox Tyler Lepley Renee Lawless Aaron O'Connell Peter Parros Angela Robinson Gavin Houston Eva Tamargo John Schneider Jaclyn Betham Shari Headley Allison McAtee
Danielle Deadwyler Brett Davis Jon Chaffin Presilah Nunez Nicholas James Nick Sagar Antoinette Robertson Theme music composer Elvin Ross Country of origin
United States Original language (s) English No. of seasons 6 No. of episodes 138 (list of episodes) Production Executive producer (s) Tyler Perry Ozzie Areu
Mark E. Swinton Will Areu Camera setup Multiple camera Running time 42 minutes Production company (s) Tyler Perry Studios Release Original network Oprah Winfrey
Network Picture format 480i HDTV 1080i Original release May 28, 2013 (2013 - 05 - 28) -- present (present) External links Website Production website
</item 40>

<item 41>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 41>

<item 42>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 42>

<item 43>
Melbourne
Television shows are produced in Melbourne, most notably Neighbours, Kath & Kim, Winners and Losers, Offspring, Underbelly , House Husbands, Wentworth and Miss
Fisher's Murder Mysteries, along with national news-based programs such as The Project, Insiders and ABC News Breakfast. Melbourne is also known as the game
show capital of Australia; productions such as Million Dollar Minute, Millionaire Hot Seat and Family Feud are all based in Melbourne. Reality television
productions such as Dancing with the Stars, MasterChef, The Block and The Real Housewives of Melbourne are all filmed in and around Melbourne.
</item 43>

<item 44>
Miami
Miami is a major center, and a leader in finance, commerce, culture, media, entertainment, the arts, and international trade. In 2012, Miami was classified as
an Alpha−World City in the World Cities Study Group's inventory. In 2010, Miami ranked seventh in the United States in terms of finance, commerce, culture,
entertainment, fashion, education, and other sectors. It ranked 33rd among global cities. In 2008, Forbes magazine ranked Miami "America's Cleanest City", for
its year-round good air quality, vast green spaces, clean drinking water, clean streets, and city-wide recycling programs. According to a 2009 UBS study of 73
world cities, Miami was ranked as the richest city in the United States, and the world's fifth-richest city in terms of purchasing power. Miami is nicknamed the
"Capital of Latin America", is the second largest U.S. city with a Spanish-speaking majority, and the largest city with a Cuban-American plurality.
</item 44>

<item 45>
Seven Seconds (TV series)
Seven Seconds is an American crime drama web television series that follows the people involved in investigating the death of a young black boy and the boy's
family as they reel after the loss. Veena Sud is the series' creator and executive producer / showrunner, and Gavin O'Connor is the director and executive
producer. The series, produced by Fox 21 Television Studios, is based on the Russian movie The Major (2013), written and directed by Yuri Bykov. The first
season, consisting of 10 episodes, was released on Netflix on February 23, 2018.
</item 45>

<item 46>
Olympian Village, Missouri
Olympian Village is a city in Jefferson County, Missouri, United States. The population was 774 at the 2010 census. The city was named in honor of Greek myth
and culture. Some street names include Parthenon Drive, Kronos Drive, Hercules Place, Plato Place and Pheidippides Place.
</item 46>

<item 47>
Vevay, Indiana
Vevay ( ) is a town located in Jefferson Township, Switzerland County, Indiana, United States, along the Ohio River. It is the county seat of Switzerland
County. The population was 1,683 at the 2010 census.
</item 47>

<item 48>
Charleston, South Carolina
Founded in 1670 as Charles Town in honor of King Charles II of England, Charleston adopted its present name in 1783. It moved to its present location on Oyster
Point in 1680 from a location on the west bank of the Ashley River known as Albemarle Point. By 1690, Charles Town was the fifth-largest city in North America,
and it remained among the 10 largest cities in the United States through the 1840 census. With a 2010 census population of 120,083  (and a 2014 estimate of
130,113), current trends put Charleston as the fastest-growing municipality in South Carolina. The population of the Charleston metropolitan area, comprising
Berkeley, Charleston, and Dorchester Counties, was counted by the 2014 estimate at 727,689 – the third-largest in the state – and the 78th-largest metropolitan
statistical area in the United States.
</item 48>

<item 49>
Out Where the Buses Don't Run
"Out Where the Buses Don't Run" is the third episode of the of the American crime drama television series "Miami Vice". The episode first aired on NBC on 18
October 1985. It featured guest star Bruce McGill as an eccentric retired police officer attempting to aid Metro-Dade detectives James "Sonny" Crockett and
Ricardo "Rico" Tubbs in the search for a missing drug lord.
</item 49>

<item 50>
Charleston, South Carolina
The Charleston-North Charleston-Summerville Metropolitan Statistical Area consists of three counties: Charleston, Berkeley, and Dorchester. As of the 2013 U.S.
Census, the metropolitan statistical area had a total population of 712,239 people. North Charleston is the second-largest city in the Charleston-North
Charleston-Summerville Metropolitan Statistical Area and ranks as the third-largest city in the state; Mount Pleasant and Summerville are the next-largest
cities. These cities combined with other incorporated and unincorporated areas along with the city of Charleston form the Charleston-North Charleston Urban Area
with a population of 548,404 as of 2010. The metropolitan statistical area also includes a separate and much smaller urban area within Berkeley County, Moncks
Corner (with a 2000 population of 9,123).
</item 50>
=== END ITEM id=7ca6795db1a5b72b ===
