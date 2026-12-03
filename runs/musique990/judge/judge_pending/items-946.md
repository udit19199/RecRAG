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

=== ITEM id=618f990f1164e645 ===
Gold sentences and facts:
Sentence 0: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 0.0: The Tucson metro area is served by many local television stations.
  Fact 0.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 0.2: The Tucson DMA has 433,310 homes, which is 0.39% of the total U.S.
  Fact 0.3: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 0.4: KVOA 4 is an NBC station serving Tucson.
  Fact 0.5: KGUN 9 is an ABC station serving Tucson.
  Fact 0.6: KMSB-TV 11 is a Fox station serving Tucson.
  Fact 0.7: KOLD-TV 13 is a CBS station serving Tucson.
  Fact 0.8: KTTU 18 is a My Network TV station serving Tucson.
  Fact 0.9: KWBA 58 is a The CW station serving Tucson.
  Fact 0.10: KUAT-TV 6 is a PBS affiliate.
  Fact 0.11: KUAT-TV 6 is run by the University of Arizona.
  Fact 0.12: KUAS 27 is a sister station of KUAT-TV 6.
  Fact 0.13: KUAS 27 is run by the University of Arizona.
Sentence 1: Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post office closed and the town has been abandoned since.
  Fact 1.0: Allen, also known as Allen City, is a ghost town in Pima County in southern Arizona.
  Fact 1.1: Allen was founded fifty miles southeast of Ajo, c. 1880.
  Fact 1.2: The post office of Allen closed by 1886.
  Fact 1.3: Allen has been abandoned since 1886.
Sentence 2: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 2.0: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona.
  Fact 2.1: Pima County Natural Resources, Parks and Recreation manages the natural resources, parks, and recreation offerings within Pima County.
  Fact 2.2: Tucson, AZ is included within Pima County.

Retrieved items:
<item 1>
KCIX
KCIX (105.9 FM) is a commercial radio station located in Garden City, Idaho, broadcasting to the Boise, Idaho, area. KCIX airs a hot adult contemporary music
format.
</item 1>

<item 2>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 2>

<item 3>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 3>

<item 4>
WCCO-TV
WCCO-TV, virtual channel 4 (UHF digital channel 32), is a CBS owned-and-operated television station, licensed to Minneapolis, Minnesota, United States and
serving the Twin Cities television market. The station is owned by the CBS Television Stations subsidiary of CBS Corporation. WCCO-TV's studios are located on
South 11th Street along Nicollet Mall in downtown Minneapolis, and its transmitter is located at the Telefarm complex in Shoreview, Minnesota.
</item 4>

<item 5>
Bozeman, Montana
Bozeman is a city in and the seat of Gallatin County, Montana, United States. Located in southwest Montana, the 2010 census put Bozeman's population at 37,280
and by 2016 the population rose to 45,250, making it the fourth largest city in Montana. It is the principal city of the Bozeman, MT Micropolitan Statistical
Area, consisting of all of Gallatin County with a population of 97,304. It is the largest Micropolitan Statistical Area in Montana and is the third largest of
all of Montana's statistical areas.The city is named after John M. Bozeman who established the Bozeman Trail and was a founder of the town in August 1864. The
town became incorporated in April 1883 with a city council form of government and in January 1922 transitioned to its current city manager/city commission form
of government. Bozeman was elected an All-America City in 2001 by the National Civic League.Bozeman is home to Montana State University. The local newspaper is
the Bozeman Daily Chronicle, and the city is served by Bozeman Yellowstone International Airport.
</item 5>

<item 6>
Tucson, Arizona
On Sentinel Peak (also known as "'A' Mountain"), just west of downtown, there is a giant "A" in honor of the University of Arizona. Starting in about 1916, a
yearly tradition developed for freshmen to whitewash the "A", which was visible for miles. However, at the beginning of the Iraq War, anti-war activists painted
it black. This was followed by a paint scuffle where the "A" was painted various colors until the city council intervened. It is now red, white and blue except
when it is white or another color decided by a biennial election. Because of the three-color paint scheme often used, the shape of the A can be vague and
indistinguishable from the rest of the peak. The top of Sentinel Peak, which is accessible by road, offers an outstanding scenic view of the city looking
eastward. A parking lot located near the summit of Sentinel Peak was formerly a popular place to watch sunsets or view the city lights at night.
</item 6>

<item 7>
Canyon, Texas
Canyon is a city in, and the county seat of, Randall County, Texas, United States. The population was 13,303 at the 2010 census. It is part of the Amarillo,
Texas, metropolitan statistical area. Canyon is the home of West Texas A&M University and Panhandle–Plains Historical Museum, and the world-famous outdoor
musical drama "Texas".
</item 7>

<item 8>
San Angelo Museum of Fine Arts
The San Angelo Museum of Fine Arts is an art museum serving 14 counties located in San Angelo, Texas. The museum features a growing permanent collection and is
home to traveling exhibitions. In addition, it features a research library, an education wing, a rooftop sculpture collection, and community meeting space.
</item 8>

<item 9>
Leisure World, Arizona
Leisure World Arizona is a gated, resort style adult community located in Mesa, Arizona. The community is located about one mile north of U.S. Route 60 on Power
Road. The community is bounded by Southern Avenue, Broadway and Power Roads and the Roosevelt Water Conservation District Canal on the west. The Superstition
Mountains to the east serve as a backdrop to Leisure World Arizona. It is near three major freeway systems.
</item 9>

<item 10>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 10>

<item 11>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 11>

<item 12>
KTRP (AM)
KTRP (1450 AM) is a radio station licensed to serve the community of Notus, Idaho, United States. The station is owned by Centro Familiar Cristiano. KTRP is
silent .
</item 12>

<item 13>
CKMP-FM
CKMP-FM is a Canadian radio station serving Calgary, Alberta broadcasting at 90.3 FM. Owned by Stingray Group, it broadcasts a CHR format branded as "90.3 Amp
Radio". The station first signed on the air in 2007 as an alternative rock station branded as "Fuel 90.3" with its original call letters CFUL-FM, before
adopting its current format in 2009. CKMP's studios are located on Centre Street in Eau Claire, while its transmitter is located on Old Banff Coach Road.
</item 13>

<item 14>
Eric Marcus Municipal Airport
Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States. It is located north of the central business district
of Ajo and is about southwest of Phoenix. The airport was renamed on February 11, 2006; it was formerly known as Ajo Municipal Airport.
</item 14>

<item 15>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 15>

<item 16>
Allen, Arizona
Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post
office closed and the town has been abandoned since.
</item 16>

<item 17>
CILB-FM
CILB-FM is a Canadian radio station broadcasting a classic hits format at 103.5 FM in Lac La Biche, Alberta. The station is branded as boom 103.5 and was owned
by Newcap Broadcasting until they were bought out by Stingray Digital.
</item 17>

<item 18>
KYSE
KYSE is a Regional Mexican radio station at 94.7 FM in El Paso, Texas, airing the "La Tricolor " format from its owner, Entravision Communications. The station
has been an Alternative Rock station KHRO (Hero 94.7) and Country stations KATM and KSET. Its studio facilities are located on North Mesa Street/Highway 20 in
northwest El Paso, and its transmitter is located atop the Franklin Mountains in the El Paso city limits.
</item 18>

<item 19>
Area code 404
Area code 404 of the North American Numbering Plan (NANP) identifies a numbering plan area (NPA) that covers Atlanta, Georgia and its closest suburbs, roughly
the area encircled by Interstate 285. It is an enclave area code, completely surrounded by area code 770, which serves most of Atlanta's suburbs. Both 404 and
770 are overlaid by area codes 678 and 470.
</item 19>

<item 20>
WNAM
WNAM (1280 AM) is an adult standards formatted radio station licensed to Neenah-Menasha, Wisconsin, that serves the Appleton-Oshkosh area. The station is owned
by Cumulus Media. It uses the "America's Best Music" format supplied by co-owned Westwood One, that combines soft oldies and soft adult contemporary music with
a few standards songs each hour.
</item 20>

<item 21>
Jeffrey Peterson
In 2005, Peterson was appointed to the cross-border transactions committee of the Arizona Department of Real Estate. The committee is focused on international
real estate transactions between residents of Arizona and Mexico. In the same year, he was appointed as the chairman of the Technology Subcommittee of the 2006
Executive Bond Committee, by Phoenix Mayor Phil Gordon. The $850 million bond initiative was approved by voters in March 2006. He also financially supported the
March 25, 2006, and April 10, 2006, reform marches organized by immigrants and he was a co-host at a June 1, 2006, fundraiser for Arizona Senatorial candidate
Jim Pederson, featuring former president, Bill Clinton. Jeffrey held a fundraiser at his residence for Barack Obama featuring Democratic National Committee
Chairman Howard Dean and actress Scarlett Johansson on August 21, 2008. Peterson was named as a co-host at an October 19, 2016 fundraising event for Democratic
candidate Hillary Clinton featuring Chelsea Clinton at a private residence in Phoenix.In 2013, Peterson was appointed to the Board of Directors of the U.S.
Philippines Society, a Washington, D.C.
</item 21>

<item 22>
La Paz Valley, Arizona
La Paz Valley is a census-designated place in La Paz County, Arizona, United States. Its population was 699 as of the 2010 census.
</item 22>

<item 23>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 23>

<item 24>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 24>

<item 25>
KOLL
KOLL (106.3 FM, "La Zeta") is a radio station licensed in Lonoke, Arkansas, broadcasting to the Little Rock, Arkansas, area. KOLL airs Regional Mexican music
format. The station's studios are located in West Little Rock, and the transmitter tower is located near Pettus.
</item 25>

<item 26>
WWPT
WWPT (90.3 FM, "Wrecker Radio") is a high school radio station licensed to serve Westport, Connecticut. The station is owned by Staples High School and licensed
to the Westport Board of Education. It airs a high school radio format.
</item 26>

<item 27>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 27>

<item 28>
CKMX
CKMX is a Canadian radio station, broadcasting at 1060 AM in Calgary, Alberta owned by Bell Media. The station broadcasts a comedy format branded on-air as
Funny 1060AM. CKMX's studios are located on Centre Street in Eau Claire, while its transmitters are located near Southeast Calgary. At night it can be heard as
far west as Battle Ground, Washington and Snohomish, Washington.
</item 28>

<item 29>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 29>

<item 30>
Isotopes Park
Isotopes Park is a minor league baseball stadium located in Albuquerque, New Mexico and is the home field of the Albuquerque Isotopes of the Pacific Coast
League, the Triple-A affiliate of the Colorado Rockies. The facility was also previously used by the baseball program of the University of New Mexico. The
stadium also hosts New Mexico United, an expansion team in the United Soccer League that began play in 2019.
</item 30>

<item 31>
KNCH
KNCH (90.1 FM) is the National Public Radio station for the Concho Valley of west-central Texas. Licensed to San Angelo, it is owned by Texas Tech University
and operated out of Texas Tech's campus in Lubbock. However, it is branded as a separate station.
</item 31>

<item 32>
WHKP
WHKP is a radio station broadcasting at 1450 on the AM dial in Hendersonville, North Carolina. The call letters stand for Where the Heavens Kiss the Peaks.
</item 32>

<item 33>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 33>

<item 34>
Antelope Wells, New Mexico
Antelope Wells is a small unincorporated community in Hidalgo County, New Mexico, United States. The community is located along the Mexico – United States
border, in the New Mexico Bootheel region, located across the border from the small settlement of El Berrendo, Chihuahua, Mexico. Despite its name, there are
neither antelope nor wells in the area. The name comes from an old ranch, located north of the current community. The only inhabitants of the community are
United States Customs and Border Protection employees.
</item 34>

<item 35>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 35>

<item 36>
Oklahoma, Clearfield County, Pennsylvania
Oklahoma is a census-designated place located in Sandy Township, Clearfield County, in the state of Pennsylvania. As of the 2010 census the population was 782.
It is bordered to the northwest by the city of DuBois.
</item 36>

<item 37>
North Abington Township, Lackawanna County, Pennsylvania
North Abington Township is a township in Lackawanna County, Pennsylvania, United States. It is located approximately north of Scranton, Pennsylvania, and is
located in the growing suburban area known as the "Abingtons". North Abington is also approximately north of Clarks Summit and borders Waverly Township and
Dalton Borough to the south, as well as Benton Township to the north. The population was 703 at the 2010 census.
</item 37>

<item 38>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 38>

<item 39>
Drexel Heights, Arizona
Drexel Heights is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 27,749 at the 2010 census.
</item 39>

<item 40>
KFGY
KFGY is a commercial radio station licensed to Healdsburg, California, broadcasting to the Santa Rosa, California area on 92.9 FM. Its programming is also
broadcast on translator K300AO at 107.9 MHz, licensed to Santa Rosa.
</item 40>

<item 41>
WFBG
WFBG (1290 AM) is a news/talk radio station broadcasting in Altoona, Pennsylvania. WFBG originally broadcast on the frequency of 1310 kilohertz and was known as
"The Voice of the Alleghenies".
</item 41>

<item 42>
WKDM
WKDM 1380 is a United States ethnic brokered radio station licensed to New York City. The station is owned by Multicultural Broadcasting and airs programming in
Mandarin Chinese, 24 hours a day from Monday to Friday. On the weekends, it broadcasts in Mexican Spanish for a Mexican audience. Its transmitting facility is
located in Carlstadt, New Jersey.
</item 42>

<item 43>
Haysville, Pennsylvania
Haysville is a borough in Allegheny County, Pennsylvania, U.S., along the Ohio River. The population was 70 according to the 2010 census, making it the
least-populated municipality (out of 130) in Allegheny County.
</item 43>

<item 44>
Horse Mesa Dam
The Horse Mesa Dam is a concrete thin arch dam located in the Superstition Mountains, northeast of Phoenix in Maricopa County, Arizona.
</item 44>

<item 45>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 45>

<item 46>
Fox Sports West and Prime Ticket
Fox Sports West and Prime Ticket are American regional sports networks owned by The Walt Disney Company, and operate as Fox Sports Networks affiliates. The
channels broadcast regional coverage of professional and collegiate sports events in California, focusing primarily on professional sports teams based in the
Greater Los Angeles area. Fox Sports West and Prime Ticket maintain general offices and studios based at the Staples Center in Downtown Los Angeles.
</item 46>

<item 47>
CBC Television
Some stations that broadcast from smaller cities are private affiliates of the CBC, that is, stations which are owned by commercial broadcasters but
predominantly incorporate CBC programming within their schedules. Such stations generally follow the CBC schedule, airing a minimum 40 hours per week of network
programming. However, they may opt out of some CBC programming in order to air locally produced programs, syndicated series or programs purchased from other
broadcasters, such as CTV Two, which do not have a broadcast outlet in the same market. In these cases, the CBC programming being displaced may be broadcast at
a different time than the network, or may not be broadcast on the station at all. Most private affiliates generally opt out of CBC's afternoon schedule and
Thursday night arts programming. Private affiliates carry the 10 p.m. broadcast of The National as a core part of the CBC schedule, but generally omitted the 11
p.m. repeat (which is no longer broadcast). Most private affiliates produce their own local newscasts for a duration of at least 35 minutes. Some of the private
affiliates have begun adding CBC's overnight programming to their schedules since the network began broadcasting 24 hours a day.
</item 47>

<item 48>
Albeni Falls Dam
Albeni Falls Dam is located on the Pend Oreille River between Oldtown, Idaho, and Priest River, Idaho. It is located on the site of a natural waterfall named
Albeni Falls, named after early pioneer Albeni Poirier.
</item 48>

<item 49>
CKRD-FM
Owned by Touch Canada Broadcasting (2006) Inc. (the general partner) and 1188011 Alberta Ltd. and Touch Canada Broadcasting Inc. (the limited partners),
carrying on business as Touch Canada Broadcasting Limited Partnership, the station received Canadian Radio-television and Telecommunications Commission on
December 8, 2009.
</item 49>

<item 50>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 50>

<item 51>
American Chronicles
American Chronicles is a documentary television program that was broadcast by Fox Broadcasting Company as part of its 1990 fall lineup.
</item 51>

<item 52>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 52>

<item 53>
KAGH-FM
KAGH-FM (104.9 FM, "Today's Country 104.9") is a radio station licensed to serve Crossett, Arkansas, United States. The station is owned by Crossett Radio and
licensed to Peggy S. Medlin's Ashley County Broadcasters, Inc.
</item 53>

<item 54>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 54>

<item 55>
Yuma County Library District
The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main
Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie
library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions
and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch
Library in downtown Yuma.
</item 55>

<item 56>
WHOS
WHOS (800 AM, "The Big Talker") is a radio station licensed to serve Decatur, Alabama, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Capstar TX Limited Partnership. WHOS is one of five stations in the Huntsville, Alabama, market owned by iHeartMedia, Inc.. The
station is also simulcast on WBHP at 1230 AM in Huntsville, a 106.5 FM broadcast translator in Huntsville, and on WQRV-HD2 (HD Radio). Its studios are located
in Madison, Alabama and its transmitter is located in West Decatur, Alabama.
</item 56>

<item 57>
KLAG
KLAG (91.7 FM) is a radio station licensed to serve Alamogordo, New Mexico. The station is owned by Educational Media Foundation. It airs an adult contemporary
Christian music format.
</item 57>

<item 58>
DXAQ-AM
DXAQ (1404 kHz Davao City) Kingdom Radio was a flagship AM station of ACQ-Kingdom Broadcasting Network in the Philippines. The station's studio is located along
Philippine-Japan Friendship Highway, Catitipan in Davao City.
</item 58>

<item 59>
WEBZ
WEBZ is a commercial Urban Adult Contemporary radio station located in Mexico Beach, Florida (Panama City metro). Owned by iHeartMedia, the station broadcasts
at 99.3 MHz. WEBZ airs an Urban Adult Contemporary format branded as "99-3 The Beat".
</item 59>

<item 60>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 60>

<item 61>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 61>

<item 62>
Alpena Power Company
Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and
the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
</item 62>

<item 63>
WRMN
WRMN (1410 AM) is an American radio station licensed to serve the community of Elgin, Illinois. The station's broadcast license is held by Elgin Community
Broadcasting LLC.
</item 63>

<item 64>
999 ABC Broken Hill
999 ABC Broken Hill is an ABC Local Radio station based in Broken Hill and broadcasting to the surrounding outback region in New South Wales, including the
towns of Menindee, White Cliffs and Silverton.
</item 64>

<item 65>
Arlington, Texas
According to the U.S. Census Bureau's estimate, the city had a population of 396,394 in 2017, making it the second-largest city in the county (after Fort Worth)
and the third-largest in the metropolitan area. Arlington is the forty-eighth-most populous city in the United States, the seventh-most populous city in the
state of Texas, and the largest city in the state that is not a county seat.
</item 65>

<item 66>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 66>

<item 67>
Peggy Littleton
Peggy "Peg" Littleton is the county commissioner for Colorado Springs, Colo., the second-largest city in Colorado and the 41st-largest city in the United
States. Her Commissioner District 5 is a jurisdiction of El Paso County, Colo., the state's most populous county.
</item 67>

<item 68>
Plymouth
Plymouth is the regional television centre of BBC South West. A team of journalists are headquartered at Plymouth for the ITV West Country regional station,
after a merger with ITV West forced ITV Westcountry to close on 16 February 2009. The main local newspapers serving Plymouth are The Herald and Western Morning
News with Radio Plymouth , BBC Radio Devon, Heart South West , and Pirate FM being the main local radio stations.
</item 68>

<item 69>
KQBA
KQBA (107.5 FM, "Outlaw Country") is an American radio station licensed to Los Alamos, New Mexico, and serving the Santa Fe area and northern New Mexico. It is
owned by Hutton Broadcasting and has a country music format.
</item 69>

<item 70>
Alvarado Transportation Center
The Alvarado Transportation Center (ATC) is a multimodal transit hub located at 100 1st Street SW in Downtown Albuquerque, New Mexico. The complex was built as
a hub for Albuquerque's regional transit system and as a replacement for Albuquerque's previous bus depot and train station. The center serves ABQ RIDE, Amtrak,
Greyhound Lines, and the New Mexico Rail Runner Express commuter rail line.
</item 70>

<item 71>
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 71>

<item 72>
Pleasant Hill, Saline County, Arkansas
Pleasant Hill is an unincorporated community in Saline County, Arkansas, United States. Pleasant Hill is north of Benton. The Pleasant Hill Methodist Church,
which is listed on the National Register of Historic Places, is located in Pleasant Hill. Pleasant Hill was established before the Civil War as an agricultural
community. The church has historically served as a community center and hosts a community reunion on the third Sunday of July each year.
</item 72>

<item 73>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 73>

<item 74>
Quail, Texas
Quail is a rural small town and census-designated place in Collingsworth County, Texas, United States. The population was 19 at the 2010 census, down from 33 at
the 2000 census. The town has a post office, a general store, a small hotel and an income tax service.
</item 74>

<item 75>
CJXX-FM
CJXX-FM is a Canadian radio station, broadcasting at 93.1 FM in Grande Prairie, Alberta. Owned by the Jim Pattison Broadcast Group, the station is branded as
Big Country 93.1 and broadcasts a country music format.
</item 75>

<item 76>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 76>

<item 77>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 77>

<item 78>
Summit, Arizona
Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
</item 78>

<item 79>
WXKC
WXKC (99.9 FM, "Classy 100") is a radio station in Erie, Pennsylvania. It plays adult contemporary music and is owned by Cumulus Media.
</item 79>

<item 80>
Phoenix, Arizona
Phoenix has a subtropical desert climate (Köppen climate classification BWh), typical of the Sonoran Desert. Phoenix has long, extremely hot summers and short,
mild to warm winters. The city is located within the sunniest region in the world. Measuring 3,872 hours of bright sunshine annually, Phoenix receives the most
sunshine of any major city on Earth. Average high temperatures in summer are the hottest of any major city in the United States. On average, there are 107 days
annually with a high of at least 100 ° F (38 ° C) including most days from late May through early October. Highs top 110 ° F (43 ° C) an average of 18 days
during the year. On June 26, 1990, the temperature reached an all - time recorded high of 122 ° F (50 ° C). Despite the city's claim to the most extreme heat in
summer, however, it does not have the highest average annual temperature in the contiguous United States. In that respect, it comes second to Miami; Phoenix has
an average daily temperature of 75 ° F (24 ° C), compared to Miami's 77 ° F (25 ° C).
</item 80>

<item 81>
CBC Television
Private CBC affiliates are not as common as they were in the past, as many such stations have been purchased either by the CBC itself or by Canwest Global or
CHUM Limited, respectively becoming E! or A-Channel (later A, now CTV Two) stations. One private CBC affiliate, CHBC-TV in Kelowna, joined E! (then known as CH)
on February 27, 2006. When a private CBC affiliate reaffiliates with another network, the CBC has normally added a retransmitter of its nearest O&O station to
ensure that CBC service is continued. However, due to an agreement between CHBC and CFJC-TV in Kamloops, CFJC also disaffiliated from the CBC on February 27,
2006, but no retransmitters were installed in the licence area. Former private CBC affiliates CKPG-TV Prince George and CHAT-TV Medicine Hat disaffiliated on
August 31, 2008 and joined E!, but the CBC announced it will not add new retransmitters to these areas. Incidentally, CFJC, CKPG and CHAT are all owned by an
independent media company, Jim Pattison Group.
</item 81>

<item 82>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 82>

<item 83>
KPBD
KPBD (89.3 FM) is a defunct American non-commercial educational radio station that was licensed to serve the community of Big Spring, the county seat of Howard
County, Texas. The station's broadcast license was held by Paulino Bernal Evangelism. The station began broadcasting in June 2005 and went dark in May 2009
which led to the cancellation of the station's broadcast license in June 2011.
</item 83>

<item 84>
Pima County Natural Resources, Parks and Recreation
Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation
offerings within Pima County including Tucson, AZ.
</item 84>

<item 85>
Lake Ray Hubbard Transit Center
Lake Ray Hubbard Transit Center is a small bus-only station located on Duck Creek Dr. west of Broadway (Belt Line Rd.) in Garland, Texas (U.S.A.). It is owned
and operated by Dallas Area Rapid Transit, whose buses mostly serve Lake Ray Hubbard as well as South Garland Transit Center and Downtown Garland Station
</item 85>

<item 86>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 86>

<item 87>
WYYU
WYYU FM 104.5 ("Mixx 104-5", pronounced "mix one oh four five") is a radio station broadcasting an adult contemporary music format, and licensed to serve
Dalton, Georgia, United States. The station is owned by North Georgia Radio Group, L.P. and features programming from CBS Radio and Westwood One.
</item 87>

<item 88>
KRSU (FM)
KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music
Network", originating from KSJN in Minneapolis/St. Paul.
</item 88>

<item 89>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 89>

<item 90>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 90>

<item 91>
CFVR-FM
CFVR-FM is a Canadian radio station serving Fort McMurray, Alberta, Canada, broadcasting at 103.7 FM with a hot adult contemporary format branded on-air as Mix
103.7.
</item 91>

<item 92>
ABC Riverina
ABC Riverina is an ABC Local Radio station based in Wagga Wagga and broadcasting to the Riverina and Murrumbidgee Irrigation Area regions in New South Wales.
This includes the towns and cities of Griffith, Goulburn, Leeton and Hay.
</item 92>

<item 93>
KPSD-FM
KPSD-FM (97.1 FM) is a radio station licensed to Eagle Butte, South Dakota. The station is owned by the South Dakota Bureau of Information and
Telecommunication, and is an affiliate of South Dakota Public Broadcasting's radio network.
</item 93>

<item 94>
Phoenix (German TV station)
Phoenix (stylised as phoenıx) is a German free-to-air television channel which is operated jointly by public-service broadcasters ARD and ZDF. It broadcasts
documentaries, news, special events coverage and discussion programmes. Phoenix's headquarters are in Bonn, the former West German capital.
</item 94>

<item 95>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 95>

<item 96>
WXBX
WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX
is owned and operated by Three Rivers Media Corporation.
</item 96>

<item 97>
KINT-FM
KINT-FM (93.9 FM) is licensed to serve El Paso, Texas. The station is currently owned by Entravision Communications. The station is airing a format called "La
Suavecita", licensed to El Paso. Its studio facilities are located on North Mesa Street/Highway 20 in northwest El Paso, and its transmitter is located atop the
Franklin Mountains in the El Paso city limits.
</item 97>

<item 98>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 98>

<item 99>
Addison Transit Center
Addison Transit Center is a bus-only station located along Quorum Drive and Addison Road in Addison, Texas (USA). The station opened in 1999. This transit
center will become a future rail station on the Silver Line as part of DART's 2030 Transit System Plan.
</item 99>

<item 100>
American Bandstand
"American Bandstand" premiered locally in late March 1950 as Bandstand on Philadelphia television station WFIL-TV Channel 6 (now WPVI-TV), as a replacement for
a weekday movie that had shown predominantly British films. Hosted by Bob Horn as a television adjunct to his radio show of the same name on WFIL radio,
"Bandstand" mainly featured short musical films produced by Snader Telescriptions and Official Films, with occasional studio guests. This incarnation was an
early predecessor of sorts of the music video shows that became popular in the 1980s, featuring films that are themselves the ancestors of music videos.
</item 100>
=== END ITEM id=618f990f1164e645 ===

=== ITEM id=4933633d13dfb18f ===
Gold sentences and facts:
Sentence 0: The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s, leading to the American Revolution. The independent nation collected taxes on imports (``tariffs ''), whiskey, and (for a while) on glass windows. States and localities collected poll taxes on voters and property taxes on land and commercial buildings. There are state and federal excise taxes. State and federal inheritance taxes began after 1900, while the states (but not the federal government) began collecting sales taxes in the 1930s. The United States imposed income taxes briefly during the Civil War and the 1890s. In 1913, the 16th Amendment was ratified, permanently legalizing an income tax.
  Fact 0.0: The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s.
  Fact 0.1: The colonial protest against British taxation policy led to the American Revolution.
  Fact 0.2: The independent nation collected taxes on imports ('tariffs').
  Fact 0.3: The independent nation collected taxes on whiskey.
  Fact 0.4: The independent nation collected taxes on glass windows for a while.
  Fact 0.5: States and localities collected poll taxes on voters.
  Fact 0.6: States and localities collected property taxes on land and commercial buildings.
  Fact 0.7: There are state and federal excise taxes.
  Fact 0.8: State and federal inheritance taxes began after 1900.
  Fact 0.9: The states, but not the federal government, began collecting sales taxes in the 1930s.
  Fact 0.10: The United States imposed income taxes briefly during the Civil War.
  Fact 0.11: The United States imposed income taxes briefly during the 1890s.
  Fact 0.12: In 1913, the 16th Amendment was ratified.
  Fact 0.13: The 16th Amendment permanently legalized an income tax.
Sentence 1: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 1.0: In 1864, as feared by Jeremy F. Gilmer, Atlanta became the target of a major Union invasion.
  Fact 1.1: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 1.2: The battles in metropolitan Atlanta included the Battle of Peachtree Creek.
  Fact 1.3: The battles in metropolitan Atlanta included the Battle of Atlanta.
  Fact 1.4: The battles in metropolitan Atlanta included the Battle of Ezra Church.
  Fact 1.5: The battles in metropolitan Atlanta included the Battle of Jonesboro.
  Fact 1.6: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 1.7: Hood evacuated Atlanta after a five-week siege mounted by Union Gen. William Sherman.
  Fact 1.8: Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 2: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 2.0: 'Dunn Dunn' was produced by Born Immaculate and DJ Pooh.
  Fact 2.1: 'Dunn Dunn' is the second single from Shawty Lo's debut solo album, 'Units in the City'.
  Fact 2.2: Part of Shawty Lo's third single, 'Foolish,' is played at the end of 'Dunn Dunn'.
  Fact 2.3: At the end of the 'Dunn Dunn' video, 'to be continued' is seen on the screen.
Sentence 3: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 3.0: The discography of Shawty Lo covers an American hip hop recording artist from Atlanta, Georgia.
  Fact 3.1: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 3.2: The discography of Shawty Lo consists of one studio album.
  Fact 3.3: The discography of Shawty Lo consists of one posthumous album.
  Fact 3.4: The discography of Shawty Lo consists of 15 mixtapes.
  Fact 3.5: The discography of Shawty Lo consists of 20 singles, including 12 as a featured artist.

Retrieved items:
<item 1>
Justin Tuveri
Justin Tuveri (May 13, 1898 – October 5, 2007) was, at age 109, one of the last Italian veterans of the First World War and a French citizen at the time of his
death.
</item 1>

<item 2>
Thomas Plunkett
Thomas Plunkett (1841 - March 10, 1885) was a color bearer during the American Civil War. He carried the banner of the 21st Regiment Massachusetts Volunteer
Infantry at the Battle of Fredericksburg when a cannon blast took away both of his arms and wounded him in the chest. He pressed the flag against his chest with
what remained of his arms and continued until one of the color guard took the flag from him so he could retire. Both of his arms were eventually amputated, and
it would take another two years for him to recover. For his actions during the battle Plunkett received the Medal of Honor. Battery Plunkett, a battery of two
4-inch rapid firing guns at Fort Warren on Georges Island in Boston Harbor (MA), was completed in 1899 and named in his honor.
</item 2>

<item 3>
History of taxation in the United States
The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s, leading to the American Revolution.
The independent nation collected taxes on imports (``tariffs ''), whiskey, and (for a while) on glass windows. States and localities collected poll taxes on
voters and property taxes on land and commercial buildings. There are state and federal excise taxes. State and federal inheritance taxes began after 1900,
while the states (but not the federal government) began collecting sales taxes in the 1930s. The United States imposed income taxes briefly during the Civil War
and the 1890s. In 1913, the 16th Amendment was ratified, permanently legalizing an income tax.
</item 3>

<item 4>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 4>

<item 5>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 5>

<item 6>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 6>

<item 7>
History of taxation in the United States
Congress enacted an income tax in October 1913 as part of the Revenue Act of 1913, levying a 1% tax on net personal incomes above $3,000, with a 6% surtax on
incomes above $500,000. By 1918, the top rate of the income tax was increased to 77% (on income over $1,000,000, equivalent of 15,300,000 in 2012 dollars) to
finance World War I. The average rate for the rich however, was only 15%. The top marginal tax rate was reduced to 58% in 1922, to 25% in 1925 and finally to
24% in 1929. In 1932 the top marginal tax rate was increased to 63% during the Great Depression and steadily increased, reaching 94% (on all income over
$200,000, equivalent of 2,500,000 in 2012 dollars) in 1945. During World War II, Congress introduced payroll withholding and quarterly tax payments.
</item 7>

<item 8>
Gerold C. Dunn
Gerold Camarillo Dunn (July 11, 1911 – July 19, 1980) was an American attorney and jurist, who served as an Associate Justice of the California Court of Appeal
for the Second Appellate District in Division 4 from 1968 to 1977 and a Judge of the Los Angeles County Superior Court from 1967 to 1968. Dunn was appointed to
both posts by California Governor Ronald Reagan.
</item 8>

<item 9>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 9>

<item 10>
Velma Dunn
Velma Clancy Dunn (later "Ploessel", October 9, 1918 – May 8, 2007) was an American diver who competed in the 1936 Summer Olympics.
</item 10>
=== END ITEM id=4933633d13dfb18f ===

=== ITEM id=5bd7621a3796cb14 ===
Gold sentences and facts:
Sentence 0: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 0.0: Martin Luther's polemics against his Roman Catholic opponents over issues concerning Mary and the saints were harsh.
  Fact 0.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils despite his polemics.
  Fact 0.2: Theologians appear to agree that Luther adhered to the dogmas of the church concerning Mary.
  Fact 0.3: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 0.4: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 0.5: Special attention is given to the assertion that Luther, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view.
  Fact 0.6: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 0.7: The Immaculate Conception was undefined in the Church at the time of Luther's later years.
  Fact 0.8: Others maintain that Luther maintained the sinlessness of Mary throughout her life.
  Fact 0.9: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 0.10: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 0.11: Luther later stopped celebrating the feast of the Assumption of Mary.
  Fact 0.12: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 0.13: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 0.14: Luther's views on the veneration of Mary are intimately linked to his Christocentric theology and its consequences for liturgy and piety.
  Fact 0.15: Luther, while revering Mary, came to criticize the 'Papists' for blurring the line between high admiration of the grace of God wherever it is seen in a human being and religious service given to another creature.
  Fact 0.16: Luther considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 0.17: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death.
Sentence 1: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 1.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 1.1: Neighboring districts of Wittenberg are (from west clockwise) Anhalt-Bitterfeld.
  Fact 1.2: The district-free city of Dessau-Roßlau neighbors Wittenberg.
  Fact 1.3: The districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg neighbor Wittenberg.
  Fact 1.4: The district of Nordsachsen in the Free State of Saxony neighbors Wittenberg.
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 2.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.2: Luther began by criticising the sale of indulgences.
  Fact 2.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.5: The Protestant Reformation incorporated doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.6: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.7: The core motivation behind these doctrinal changes was theological.
  Fact 2.8: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 2.9: Another factor in the Reformation was the Western Schism, which eroded loyalty to the Papacy.
  Fact 2.10: Another factor in the Reformation was the perceived corruption of the Roman Curia.
  Fact 2.11: Another factor in the Reformation was the impact of humanism.
  Fact 2.12: Another factor in the Reformation was the new learning of the Renaissance that questioned much traditional thought.
Sentence 3: Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
  Fact 3.0: Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church.
  Fact 3.1: Jesus Y. Varela became the Bishop Emeritus of the Roman Catholic Diocese of Sorsogon on his retirement on April 16, 2003.
  Fact 3.2: Jesus Y. Varela was appointed bishop of Sorsogon on November 27, 1980.
  Fact 3.3: Prior to becoming bishop of Sorsogon, Jesus Y. Varela served as the first ever sitting Bishop of the then Diocese of Ozamiz.
  Fact 3.4: Jesus Y. Varela served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga.
  Fact 3.5: Jesus Y. Varela served as titular Bishop of Tatilti.

Retrieved items:
<item 1>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 1>

<item 2>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 2>

<item 3>
Graph query row:
place: Wittenberg
relationship: LOCATED_IN
district: Saxony-Anhalt
</item 3>

<item 4>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 4>

<item 5>
Kassel
Kassel (; spelled Cassel until 1928) is a city located on the Fulda River in northern Hesse, Germany. It is the administrative seat of the Regierungsbezirk
Kassel and the district of the same name and had 200,507 inhabitants in December 2015. The former capital of the state of Hesse-Kassel has many palaces and
parks, including the Bergpark Wilhelmshöhe, which is a UNESCO World Heritage Site. Kassel is also known for the "documenta" exhibitions of contemporary art.
Kassel has a public university with 25,000 students (2018) and a multicultural population (39% of the citizens in 2017 had a migration background).
</item 5>

<item 6>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 6>

<item 7>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 7>

<item 8>
Werra Viaduct, Hedemünden
The Werra viaducts near Hedemünden, Germany are two bridges crossing the valley of the river Werra. They are located in southern Lower Saxony and provide
crossings for the A 7 motorway and the Hanover-Würzburg high-speed rail line. The bridges are located 33 metres apart from each other.
</item 8>

<item 9>
Florstadt
Florstadt is a town in the Wetteraukreis, in Hesse, Germany. It is located approximately 26 kilometers (16 miles) northeast of Frankfurt am Main. It received
town privileges in 2007.
</item 9>

<item 10>
Wölfersheim
Wölfersheim is a municipality in the Wetteraukreis in Hessen, Germany. It is located approximately 34 kilometers north of Frankfurt am Main.
</item 10>
=== END ITEM id=5bd7621a3796cb14 ===

=== ITEM id=93945a9d05488252 ===
Gold sentences and facts:
Sentence 0: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 0.0: There had been significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 0.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 0.2: Luther began by criticising the sale of indulgences.
  Fact 0.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 0.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 0.5: The Protestant Reformation incorporated a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 0.6: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 0.7: The core motivation behind the Reformation's changes was theological.
  Fact 0.8: Other factors in the Reformation included the rise of nationalism.
  Fact 0.9: Other factors in the Reformation included the Western Schism, which eroded loyalty to the Papacy.
  Fact 0.10: Other factors in the Reformation included the perceived corruption of the Roman Curia.
  Fact 0.11: Other factors in the Reformation included the impact of humanism.
  Fact 0.12: Other factors in the Reformation included the new learning of the Renaissance, which questioned much traditional thought.
Sentence 1: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 1.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 1.1: Anhalt-Bitterfeld is a neighboring district of Wittenberg, lying to the west.
  Fact 1.2: The district-free city of Dessau-Roßlau is a neighboring area of Wittenberg.
  Fact 1.3: The districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg neighbor Wittenberg.
  Fact 1.4: The district of Nordsachsen in the Free State of Saxony neighbors Wittenberg.
Sentence 2: Brian Michael Noble (born 11 April 1936) is an English prelate who served in the Roman Catholic Church as the Bishop of Shrewsbury from 1995 to 2010.
  Fact 2.0: Brian Michael Noble was born on 11 April 1936.
  Fact 2.1: Brian Michael Noble is an English prelate.
  Fact 2.2: Brian Michael Noble served in the Roman Catholic Church as the Bishop of Shrewsbury.
  Fact 2.3: Brian Michael Noble was Bishop of Shrewsbury from 1995 to 2010.
Sentence 3: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 3.0: Martin Luther had harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 3.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 3.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 3.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 3.4: Special attention is given to the assertion that Luther, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view.
  Fact 3.5: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 3.6: The Immaculate Conception was undefined in the Church at the time Luther changed his position.
  Fact 3.7: Luther maintained the sinlessness of Mary throughout her life.
  Fact 3.8: Early in his life, Luther held that the Assumption of Mary was an understood fact.
  Fact 3.9: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 3.10: Luther stopped celebrating the feast of the Assumption of Mary.
  Fact 3.11: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 3.12: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary.
  Fact 3.13: Luther's treatment of Mary's veneration ranged from childlike piety to sophisticated polemics.
  Fact 3.14: Luther's views on Mary were intimately linked to his Christocentric theology.
  Fact 3.15: Luther's views on Mary had consequences for liturgy and piety.
  Fact 3.16: Luther, while revering Mary, came to criticize the 'Papists' for blurring the line between high admiration of the grace of God in a human being and religious service given to another creature.
  Fact 3.17: Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 3.18: Luther considered the Roman Catholic practice of making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 3.19: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 3.20: The sermon was preached at Wittenberg only a month before Luther's death.

Retrieved items:
<item 1>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 1>

<item 2>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 2>

<item 3>
Brian Noble (bishop)
Brian Michael Noble (born 11 April 1936) is an English prelate who served in the Roman Catholic Church as the Bishop of Shrewsbury from 1995 to 2010.
</item 3>

<item 4>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 4>

<item 5>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 5>

<item 6>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 6>

<item 7>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 7>

<item 8>
Holy Name Cathedral (Steubenville, Ohio)
Holy Name Cathedral is a Catholic cathedral in Steubenville, Ohio, United States. It is the seat of the Diocese of Steubenville.
</item 8>

<item 9>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 9>

<item 10>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 10>

<item 11>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 11>

<item 12>
David Bowden
Bowden was born in England, educated at Newcastle Boys' High School and ordained in 1960. He began his ordained ministry with curacies in Armidale and West
Tamworth. He was the incumbent at Warialda, Savona (New York, United States), Berkeley (California), Glen Innes and Terrigal. He was Archdeacon of the Central
Coast from 1985 to 1992; and of Newcastle until his ordination to the episcopate.
</item 12>

<item 13>
Mission Nuestra Señora de la Soledad
Mission Nuestra Señora de la Soledad, known colloquially as the Soledad Mission or Mission Soledad, is a Spanish mission located near the present - day town of
Soledad, California. The mission was founded by the Franciscan order on October 9, 1791 to convert the Native Americans living in the area to Catholicism. It
was the thirteenth of California's Spanish missions, and is named for Mary, Our Lady of Solitude. The town of Soledad is named for the mission.
</item 13>

<item 14>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 14>

<item 15>
Mission San Juan Capistrano (Texas)
Mission San Juan Capistrano (originally christened in 1716 as "La Misión San José de los Nazonis" and located in East Texas) was founded in 1731 by Spanish
Catholics of the Franciscan Order, on the eastern banks of the San Antonio River in present-day San Antonio, Texas. The new settlement (part of a chain of
Spanish missions) was named for a 15th-century theologian and warrior priest who resided in the Abruzzo region of Italy. The mission San Juan was named after
Saint John of Capestrano.
</item 15>

<item 16>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 16>

<item 17>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 17>

<item 18>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 18>

<item 19>
Genoveva Torres Morales
Saint Genoveva Torres Morales (3 January 1870 – 5 January 1956) was a Spanish Roman Catholic nun who established her own congregation known as the Daughters of
the Sacred Heart of Jesus and of the Holy Angels. She wanted her new congregation to focus on the care of all women. During her life and after her death, she
was referred to as an "Angel of Solitude".
</item 19>

<item 20>
Bacarra Church
Bacarra Church is a Roman Catholic church located in the municipality of Bacarra, Ilocos Norte, Philippines under the jurisdiction of the Roman Catholic Diocese
of Laoag. The church was founded by the Augustinians, who dedicated it to St. Andrew.
</item 20>
=== END ITEM id=93945a9d05488252 ===
