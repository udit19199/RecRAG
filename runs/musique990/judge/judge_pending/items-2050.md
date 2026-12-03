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

=== ITEM id=c92075de1f43660a ===
Gold sentences and facts:
Sentence 0: Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was 1,890 at the 2010 census, up from 1,372 at the 2000 census.
  Fact 0.0: Los Alamos (Spanish for 'The Cottonwoods') is a census-designated place (CDP) in Santa Barbara County, California, United States.
  Fact 0.1: Although located in the Los Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community.
  Fact 0.2: Los Alamos is connected to other cities Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities.
  Fact 0.3: Los Alamos is northwest of Los Angeles.
  Fact 0.4: Los Alamos is south of San Francisco.
  Fact 0.5: The population of Los Alamos was 1,890 at the 2010 census.
  Fact 0.6: The population of Los Alamos was up from 1,372 at the 2000 census.
Sentence 1: KQBA (107.5 FM, "Outlaw Country") is an American radio station licensed to Los Alamos, New Mexico, and serving the Santa Fe area and northern New Mexico. It is owned by Hutton Broadcasting and has a country music format.
  Fact 1.0: KQBA (107.5 FM, 'Outlaw Country') is an American radio station.
  Fact 1.1: KQBA is licensed to Los Alamos, New Mexico.
  Fact 1.2: KQBA serves the Santa Fe area and northern New Mexico.
  Fact 1.3: KQBA is owned by Hutton Broadcasting.
  Fact 1.4: KQBA has a country music format.

Retrieved items:
<item 1>
KELO-FM
KELO-FM (101.9 FM) is a radio station in Sioux Falls, South Dakota, airing an adult contemporary music format. At 92.5 FM, KELO-FM was one of the first FM radio
stations in South Dakota. It broadcasts from KELO-TV's 2000 foot tower. The station is owned by Duey E. Wright, through licensee Midwest Communications, Inc.
</item 1>

<item 2>
Al Kawd
Al Kawd is a town in south-western Yemen, near Zinjibar. It is located in the Abyan Governorate and lies on the Gulf of Aden, approximately 40 kilometres by
road east of Aden. The Wadi Bana, a major river of Yemen flows into the sea to the east of the town.
</item 2>

<item 3>
Beaconsfield, Queensland
Beaconsfield is a suburb of Mackay Region, Queensland, Australia. It is located north of Mackay. At the 2011 census, it had a population of 4,934.
</item 3>

<item 4>
Broward Correctional Institution
The Broward Correctional Institution (BCI) was a correctional facility located in the former Country Estates CDP and in Southwest Ranches, Florida, operated by
the Florida Department of Corrections. The Region IV Correctional Facility Office is located on the grounds of Broward Correctional Institution in the former
Country Estates CDP. The prison was in proximity to Pembroke Pines. It was located along Sheridan Street, near U.S. Route 27.
</item 4>

<item 5>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 5>

<item 6>
University of Kansas
The University of Kansas (KU) is a public research university and the largest in the U.S. state of Kansas. KU branch campuses are located in the towns of
Lawrence, Wichita, Overland Park, Salina, and Kansas City, Kansas, with the main campus located in Lawrence on Mount Oread, the highest location in Lawrence.
Founded March 21, 1865, the university was opened in 1866, under a charter granted by the Kansas State Legislature in 1864 following enabling legislation passed
in 1863 under the Kansas State Constitution, adopted two years after the 1861 admission of the former Kansas Territory as the 34th state into the Union
following a very famous bloody internal civil war known as "Bleeding Kansas" during the 1850s.
</item 6>

<item 7>
KPSD-FM
KPSD-FM (97.1 FM) is a radio station licensed to Eagle Butte, South Dakota. The station is owned by the South Dakota Bureau of Information and
Telecommunication, and is an affiliate of South Dakota Public Broadcasting's radio network.
</item 7>

<item 8>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 8>

<item 9>
Quail, Texas
Quail is a rural small town and census-designated place in Collingsworth County, Texas, United States. The population was 19 at the 2010 census, down from 33 at
the 2000 census. The town has a post office, a general store, a small hotel and an income tax service.
</item 9>

<item 10>
Clay Center Township, Clay County, Kansas
Clay Center Township is a township in Clay County, Kansas, USA. As of the 2000 census, its population was 368.
</item 10>

<item 11>
DXAQ-AM
DXAQ (1404 kHz Davao City) Kingdom Radio was a flagship AM station of ACQ-Kingdom Broadcasting Network in the Philippines. The station's studio is located along
Philippine-Japan Friendship Highway, Catitipan in Davao City.
</item 11>

<item 12>
Kansas Academy of Mathematics and Science
The Kansas Academy of Mathematics and Science (KAMS) is a two-year, residential, early-entrance-to-college program for U.S. high school juniors and seniors who
are academically talented in the areas of mathematics and science. Located on the Fort Hays State University campus in Hays, Kansas, students concurrently
complete their last two years of high school while earning over 60 college credits.
</item 12>

<item 13>
KCIX
KCIX (105.9 FM) is a commercial radio station located in Garden City, Idaho, broadcasting to the Boise, Idaho, area. KCIX airs a hot adult contemporary music
format.
</item 13>

<item 14>
ABC Riverina
ABC Riverina is an ABC Local Radio station based in Wagga Wagga and broadcasting to the Riverina and Murrumbidgee Irrigation Area regions in New South Wales.
This includes the towns and cities of Griffith, Goulburn, Leeton and Hay.
</item 14>

<item 15>
WOCA
WOCA is a commercial radio station in Ocala, Florida, broadcasting to the Ocala area on 1370 AM. WOCA broadcasts a variety of syndicated and
conservative-leaning programs, including "The Glenn Beck Program" and "The Clark Howard Show" each weekday, and Fox Sports Radio on weekends. The station also
produces shows for a number of local commentators. WOCA signed on on November 19, 1957 as WHYS. In 1959, the call letters were changed to WKOS. In 1965, the
station adopted a Top 40 format as WWKE. The station then switched to the current calls, WOCA in 1983.
</item 15>

<item 16>
KQBA
KQBA (107.5 FM, "Outlaw Country") is an American radio station licensed to Los Alamos, New Mexico, and serving the Santa Fe area and northern New Mexico. It is
owned by Hutton Broadcasting and has a country music format.
</item 16>

<item 17>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 17>

<item 18>
CKSY-FM
CKSY-FM is a radio station located in Chatham-Kent, Ontario. Owned by Blackburn Radio, the station broadcasts an adult contemporary format on 94.3 FM. CKSY is
co-owned with adult-hits station CKUE-FM and country-formatted CFCO-AM-FM.
</item 18>

<item 19>
Camdenton, Missouri
Camdenton is a city in Camden County, Missouri, United States. The population was 3,718 at the 2010 census. It is the county seat of Camden County. The city is
enveloped by the Lower Niangua arm of the Lake of the Ozarks and serves as a popular trade point for visitors to the area.
</item 19>

<item 20>
West Mineral, Kansas
West Mineral is a city in Cherokee County, Kansas, United States. It is the home of Big Brutus, the second largest electric shovel in the world. As of the 2010
census, the city population was 185.
</item 20>

<item 21>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 21>

<item 22>
Bissegem
Bissegem is a sub-municipality of the city of Kortrijk, Belgium. It is part of the urban area of this city. As of 2007 it had a population of 15,533.
</item 22>

<item 23>
KAGH-FM
KAGH-FM (104.9 FM, "Today's Country 104.9") is a radio station licensed to serve Crossett, Arkansas, United States. The station is owned by Crossett Radio and
licensed to Peggy S. Medlin's Ashley County Broadcasters, Inc.
</item 23>

<item 24>
CKCW-FM
CKCW-FM is a Canadian radio station broadcasting at 94.5 FM in Moncton, New Brunswick. The station plays a hot adult contemporary format branded as "K94.5" and
is owned by the Maritime Broadcasting System.
</item 24>

<item 25>
Quincy, Florida
Quincy is a city in Gadsden County, Florida, United States. The population was 7,972 at the 2010 census, up from 6,982 at the 2000 census. It is the county seat
of Gadsden County. Quincy is part of the Tallahassee, Florida Metropolitan Statistical Area.
</item 25>

<item 26>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 26>

<item 27>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 27>

<item 28>
KLAG
KLAG (91.7 FM) is a radio station licensed to serve Alamogordo, New Mexico. The station is owned by Educational Media Foundation. It airs an adult contemporary
Christian music format.
</item 28>

<item 29>
KRSU (FM)
KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music
Network", originating from KSJN in Minneapolis/St. Paul.
</item 29>

<item 30>
Qara Qarayev (Baku Metro)
Qara Qarayev is a Baku Metro station. It was opened on November 6, 1972. It was previously called Avrora and is named after Qara Qarayev.
</item 30>

<item 31>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 31>

<item 32>
Kansas City Symphony
The Kansas City Symphony (KCS) is a United States symphony orchestra based in Kansas City, Missouri. The current music director is conductor Michael Stern. The
Symphony performs at the Kauffman Center for the Performing Arts, located at 1601 Broadway Boulevard.
</item 32>

<item 33>
Central Library (Kansas City, Missouri)
The Central Library is the main library of the Kansas City Public Library system, which is located in the Library District of Downtown Kansas City, Missouri,
United States. It is situated at 14 West 10th Street, at the corner of West 10th Street and Baltimore Avenue, across Baltimore Avenue from the Kansas City Club
and up from the New York Life Building. It contains the administration of Kansas City's library system.
</item 33>

<item 34>
Bethania, Queensland
Bethania is a suburb of Logan City, Queensland, Australia. It is situated on the main Beenleigh railway line and lies south of the Logan River. The lower lying
areas near the river occasionally suffer floods.
</item 34>

<item 35>
Blue Springs, Missouri
Blue Springs is a city located in the U.S. state of Missouri and within Jackson County. Blue Springs is located 19 miles (31 km) east of downtown Kansas City,
Missouri and is the eighth largest city in the Kansas City Metropolitan Area. As of the 2010 United States Census the population was 52,575, tying it for 10th
largest city in the state of Missouri with St. Peters. In 2010, CNN / Money Magazine ranked Blue Springs 49th on its list of the 100 Best Places to Live in the
United States.
</item 35>

<item 36>
Franklin County Regional Airport
Franklin County Regional Airport , formerly known as Chambersburg Municipal Airport, is a general aviation airport located three miles (5 km) north of the
Borough of Chambersburg, in Franklin County, Pennsylvania, USA. The airport is situated approximately 45 miles southwest of Harrisburg.
</item 36>

<item 37>
KFGY
KFGY is a commercial radio station licensed to Healdsburg, California, broadcasting to the Santa Rosa, California area on 92.9 FM. Its programming is also
broadcast on translator K300AO at 107.9 MHz, licensed to Santa Rosa.
</item 37>

<item 38>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 38>

<item 39>
Doha
Doha (Arabic: الدوحة ‎ ‎, ad - Dawḥa or ad - Dōḥa, pronounced (addawħa), literally in MSA: ``the big tree '', locally:`` rounded bays'') is the capital city and
most populous city of the State of Qatar. Doha has a population of 1,351,000 in a city proper with the population close to 1.5 million. The city is located on
the coast of the Persian Gulf in the east of the country. It is Qatar's fastest growing city, with over 50% of the nation's population living in Doha or its
surrounding suburbs, and it is also the economic center of the country.
</item 39>

<item 40>
WRLS-FM
WRLS-FM (92.3 FM) is a radio station licensed to serve the community of Hayward, Wisconsin, United States. The station's broadcast license is held by
Vacationland Broadcasting, Inc.
</item 40>

<item 41>
Seattle
Seattle remained the corporate headquarters of Boeing until 2001, when the company separated its headquarters from its major production facilities; the
headquarters were moved to Chicago. The Seattle area is still home to Boeing's Renton narrow-body plant (where the 707, 720, 727, and 757 were assembled, and
the 737 is assembled today) and Everett wide-body plant (assembly plant for the 747, 767, 777, and 787). The company's credit union for employees, BECU, remains
based in the Seattle area, though it is now open to all residents of Washington.
</item 41>

<item 42>
WXBX
WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX
is owned and operated by Three Rivers Media Corporation.
</item 42>

<item 43>
CKGL
CKGL is a Canadian radio station, which broadcasts at 570 AM in Kitchener, Ontario. The station currently broadcasts a News/Talk format branded on-air as 570
News. The station is owned by Rogers Media.
</item 43>

<item 44>
Umm al Kilab
Umm al Kilab is a settlement in Qatar, located in the municipality of Ash Shamal. Owing to its propensity for vegetation, various farms are based in the area.
</item 44>

<item 45>
WOLR
WOLR (91.3 FM) is a Christian contemporary music formatted radio station licensed to serve the community of Lake City, Florida, United States. The station's
broadcast license is held by Faith Radio Network, Inc.
</item 45>

<item 46>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 46>

<item 47>
Moorooka, Queensland
Moorooka is a suburb of Brisbane, the state capital of Queensland, Australia. It is seven kilometres south of Brisbane's central business district. At the 2016
Australian census the suburb had a population of 10,368. The suburb was founded as a stop-over for journeys from Brisbane south (Logan and Albert river valleys)
and south-west (Ipswich and beyond). A section of the suburb's eastern boundary lies adjacent to Toohey Forest Park.
</item 47>

<item 48>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 48>

<item 49>
KPBD
KPBD (89.3 FM) is a defunct American non-commercial educational radio station that was licensed to serve the community of Big Spring, the county seat of Howard
County, Texas. The station's broadcast license was held by Paulino Bernal Evangelism. The station began broadcasting in June 2005 and went dark in May 2009
which led to the cancellation of the station's broadcast license in June 2011.
</item 49>

<item 50>
CKHJ
CKHJ is a Canadian radio station in Fredericton, New Brunswick broadcasting at 1260 on the AM dial. The station broadcasts a country music format under the
"Pure Country" branding. The station is owned by Bell Media which also owns sister stations CFXY-FM and CIBX-FM.
</item 50>

<item 51>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 51>

<item 52>
Bowling Green, Missouri
As of the census of 2000, there were 3,260 people, 1,290 households, and 798 families residing in the city. The population density was 1,677.0 people per square
mile (648.8/km²). There were 1,420 housing units at an average density of 730.5 per square mile (282.6/km²). The racial makeup of the city was 90.64% White,
7.67% African American, 0.12% Native American, 0.18% Asian, 0.21% from other races, and 1.17% from two or more races. Hispanic or Latino of any race were 0.74%
of the population.
</item 52>

<item 53>
WWNQ
WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station
broadcasts a country music format branded as 94.3 The Dude.
</item 53>

<item 54>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 54>

<item 55>
CJRM-FM
CJRM-FM is a Canadian radio station, broadcasting at 97.3 FM in Labrador City. It is a Francophone community radio station branded as Rafale FM. Although still
a licensed station, it has not broadcast regularly since 2015, due to a combination of technical and staffing problems.
</item 55>

<item 56>
Freeflight International Airport
Freeflight International Airport, also known as Dyess Army Airfield, is a military airbase at Roi-Namur on Kwajalein Atoll, Marshall Islands. It is owned by the
United States Army. This airport is assigned the location identifier ROI by the FAA, but has received no designation by the IATA.
</item 56>

<item 57>
KOLL
KOLL (106.3 FM, "La Zeta") is a radio station licensed in Lonoke, Arkansas, broadcasting to the Little Rock, Arkansas, area. KOLL airs Regional Mexican music
format. The station's studios are located in West Little Rock, and the transmitter tower is located near Pettus.
</item 57>

<item 58>
WRGV
WRGV (107.3 FM) is a radio station licensed to serve the community of Pensacola, Florida, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Clear Channel Broadcasting Licenses, Inc. WRGV broadcasts an urban contemporary music format to the greater Pensacola, Florida,
and Mobile, Alabama, area. Its studios are located located inside the building of unrelated television station WKRG on Broadcast Drive in Mobile, and the
transmitter is near Robertsdale, Alabama.
</item 58>

<item 59>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 59>

<item 60>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 60>

<item 61>
KAPE
KAPE (1550 AM, "Cape Radio 1550") is an American radio station licensed to serve the community of Cape Girardeau, Missouri. The station is owned by Withers
Broadcasting and the broadcast license is held by Withers Broadcasting Company of Missouri, LLC.
</item 61>

<item 62>
CKVI-FM
CKVI-FM is a Canadian community radio station, owned and operated by Kingston Collegiate and Vocational Institute in Kingston, Ontario. The station broadcasts
at 91.9 on the FM dial, and uses the on-air brand "The Cave". CKVI was the first high school radio station to be granted a broadcasting license by the CRTC.
</item 62>

<item 63>
WJTQ
WJTQ (100.7 FM) is an American commercial radio station serving the Pensacola, Florida, and Mobile, Alabama markets. The station, established in 1965, is owned
by Cumulus Media and its broadcast license is held by Cumulus Licensing, LLC. Its studios are in Pensacola and its transmitter is near Robertsdale, Alabama.
</item 63>

<item 64>
WKDM
WKDM 1380 is a United States ethnic brokered radio station licensed to New York City. The station is owned by Multicultural Broadcasting and airs programming in
Mandarin Chinese, 24 hours a day from Monday to Friday. On the weekends, it broadcasts in Mexican Spanish for a Mexican audience. Its transmitting facility is
located in Carlstadt, New Jersey.
</item 64>

<item 65>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 65>

<item 66>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 66>

<item 67>
WPFM
WPFM "K-Love" is a commercial radio station located in Panama City, Florida, licensed to broadcast on 107.9 FM. WPFM is owned and operated by Educational Media
Foundation and formerly aired a Rhythmic Top 40 music format branded as "Hot 107.9".
</item 67>

<item 68>
WAGF-FM
WAGF-FM (101.3 FM, "101.3 The Touch") is a radio station broadcasting an Urban Adult Contemporary music format. Licensed to Dothan, Alabama, United States, the
station is currently owned by Wilson Broadcasting Co., Inc.
</item 68>

<item 69>
WHOS
WHOS (800 AM, "The Big Talker") is a radio station licensed to serve Decatur, Alabama, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Capstar TX Limited Partnership. WHOS is one of five stations in the Huntsville, Alabama, market owned by iHeartMedia, Inc.. The
station is also simulcast on WBHP at 1230 AM in Huntsville, a 106.5 FM broadcast translator in Huntsville, and on WQRV-HD2 (HD Radio). Its studios are located
in Madison, Alabama and its transmitter is located in West Decatur, Alabama.
</item 69>

<item 70>
WXKC
WXKC (99.9 FM, "Classy 100") is a radio station in Erie, Pennsylvania. It plays adult contemporary music and is owned by Cumulus Media.
</item 70>

<item 71>
LaBelle Municipal Airport
LaBelle Municipal Airport is a public-use airport located south of the central business district of the city of LaBelle in Hendry County, Florida, United
States. The airport is publicly owned.
</item 71>

<item 72>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 72>

<item 73>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 73>

<item 74>
Bozeman, Montana
Bozeman is a city in and the seat of Gallatin County, Montana, United States. Located in southwest Montana, the 2010 census put Bozeman's population at 37,280
and by 2016 the population rose to 45,250, making it the fourth largest city in Montana. It is the principal city of the Bozeman, MT Micropolitan Statistical
Area, consisting of all of Gallatin County with a population of 97,304. It is the largest Micropolitan Statistical Area in Montana and is the third largest of
all of Montana's statistical areas.The city is named after John M. Bozeman who established the Bozeman Trail and was a founder of the town in August 1864. The
town became incorporated in April 1883 with a city council form of government and in January 1922 transitioned to its current city manager/city commission form
of government. Bozeman was elected an All-America City in 2001 by the National Civic League.Bozeman is home to Montana State University. The local newspaper is
the Bozeman Daily Chronicle, and the city is served by Bozeman Yellowstone International Airport.
</item 74>

<item 75>
Clay Center, Kansas
As of the census of 2000, there were 4,564 people, 1,979 households, and 1,258 families residing in the city. The population density was 1,762.4 people per
square mile (680.4/km²). There were 2,191 housing units at an average density of 846.0 per square mile (326.6/km²). The racial makeup of the city was 97.98%
White, 0.64% African American, 0.33% Native American, 0.20% Asian, 0.07% from other races, and 0.79% from two or more races. Hispanic or Latino of any race were
0.53% of the population.
</item 75>

<item 76>
CJRL-FM
CJRL-FM is a Canadian radio station, broadcasting at 89.5 FM in Kenora, Ontario. The station broadcasts an adult contemporary format branded as 89.5 The Lake.
</item 76>

<item 77>
KYSE
KYSE is a Regional Mexican radio station at 94.7 FM in El Paso, Texas, airing the "La Tricolor " format from its owner, Entravision Communications. The station
has been an Alternative Rock station KHRO (Hero 94.7) and Country stations KATM and KSET. Its studio facilities are located on North Mesa Street/Highway 20 in
northwest El Paso, and its transmitter is located atop the Franklin Mountains in the El Paso city limits.
</item 77>

<item 78>
Jerome Quinn
Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board
of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
</item 78>

<item 79>
KTRP (AM)
KTRP (1450 AM) is a radio station licensed to serve the community of Notus, Idaho, United States. The station is owned by Centro Familiar Cristiano. KTRP is
silent .
</item 79>

<item 80>
CBVE-FM
Although it is a semi-satellite of CBME-FM in Montreal, most of the station's operations are in Quebec City except for master control, which is based at the
Canadian Broadcasting Centre in Toronto.
</item 80>

<item 81>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 81>

<item 82>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 82>

<item 83>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 83>

<item 84>
CKMX
CKMX is a Canadian radio station, broadcasting at 1060 AM in Calgary, Alberta owned by Bell Media. The station broadcasts a comedy format branded on-air as
Funny 1060AM. CKMX's studios are located on Centre Street in Eau Claire, while its transmitters are located near Southeast Calgary. At night it can be heard as
far west as Battle Ground, Washington and Snohomish, Washington.
</item 84>

<item 85>
WEBZ
WEBZ is a commercial Urban Adult Contemporary radio station located in Mexico Beach, Florida (Panama City metro). Owned by iHeartMedia, the station broadcasts
at 99.3 MHz. WEBZ airs an Urban Adult Contemporary format branded as "99-3 The Beat".
</item 85>

<item 86>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 86>

<item 87>
KNCH
KNCH (90.1 FM) is the National Public Radio station for the Concho Valley of west-central Texas. Licensed to San Angelo, it is owned by Texas Tech University
and operated out of Texas Tech's campus in Lubbock. However, it is branded as a separate station.
</item 87>

<item 88>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 88>

<item 89>
Wichita City Carnegie Library Building
The Wichita City Carnegie Library Building located at 220 S. Main Street in Wichita, Kansas, Sedgwick County, Kansas, United States, is a Carnegie library built
in 1915. It was listed on the National Register of Historic Places in 1987. The two-story, limestone Beaux Arts building stands in the southwestern part of
Wichita's central business district, directly south of the old City Hall. Its façade orientation is west. The building measures approximately one hundred and
twenty-eight feet from north to south and eighty-three feet from east to west. After the completion of Wichita's present library in 1966, the Wichita City
Carnegie Library Building served as city offices and the municipal court until the Wichita Omnisphere and Science Center established its tenancy in 1976,
followed by changing tenants.
</item 89>

<item 90>
WFBG
WFBG (1290 AM) is a news/talk radio station broadcasting in Altoona, Pennsylvania. WFBG originally broadcast on the frequency of 1310 kilohertz and was known as
"The Voice of the Alleghenies".
</item 90>

<item 91>
KINT-FM
KINT-FM (93.9 FM) is licensed to serve El Paso, Texas. The station is currently owned by Entravision Communications. The station is airing a format called "La
Suavecita", licensed to El Paso. Its studio facilities are located on North Mesa Street/Highway 20 in northwest El Paso, and its transmitter is located atop the
Franklin Mountains in the El Paso city limits.
</item 91>

<item 92>
Kempegowda International Airport
Kempegowda International Airport (IATA: BLR, ICAO: VOBL) is an international airport serving Bangalore, the capital of the Indian state of Karnataka. Spread
over 4,000 acres (1,600 ha), it is located about 40 kilometres (25 mi) north of the city near the village of Devanahalli. It is owned and operated by Bangalore
International Airport Limited (BIAL), a public -- private consortium. The airport opened in May 2008 as an alternative to increased congestion at HAL Airport,
the original primary commercial airport serving the city. It is named after Kempe Gowda I, the founder of Bangalore. Kempegowda International Airport became
Karnataka's first fully solar powered airport developed by CleanMax Solar.
</item 92>

<item 93>
Rush Center, Kansas
Rush Center is a city in Rush County, Kansas, United States. As of the 2010 census, the city population was 170.
</item 93>

<item 94>
Bajzë
Bajzë is a small town in the former Kastrat Municipality, Shkodër County, northern Albania. At the 2015 local government reform it became part of the
municipality Malësi e Madhe. It has a population of 2,346.
</item 94>

<item 95>
Aérodrome Saint-Louis
The Aérodrome Saint-Louis, also called Aérodrome du Bois Gomin or Canadian Transcontinental Airways Airport, was the first airfield of the Quebec City area of
Quebec, Canada. It was located in the suburb of Sainte-Foy.
</item 95>

<item 96>
999 ABC Broken Hill
999 ABC Broken Hill is an ABC Local Radio station based in Broken Hill and broadcasting to the surrounding outback region in New South Wales, including the
towns of Menindee, White Cliffs and Silverton.
</item 96>

<item 97>
Kalamazoo Kingdom
Kalamazoo Kingdom were an American soccer team, founded in 1996. The team was a member of the United Soccer Leagues Premier Development League (PDL), the fourth
tier of the American Soccer Pyramid, until 2006, when the team left the league and the franchise was terminated.
</item 97>

<item 98>
CKRD-FM
Owned by Touch Canada Broadcasting (2006) Inc. (the general partner) and 1188011 Alberta Ltd. and Touch Canada Broadcasting Inc. (the limited partners),
carrying on business as Touch Canada Broadcasting Limited Partnership, the station received Canadian Radio-television and Telecommunications Commission on
December 8, 2009.
</item 98>

<item 99>
CILB-FM
CILB-FM is a Canadian radio station broadcasting a classic hits format at 103.5 FM in Lac La Biche, Alberta. The station is branded as boom 103.5 and was owned
by Newcap Broadcasting until they were bought out by Stingray Digital.
</item 99>

<item 100>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 100>
=== END ITEM id=c92075de1f43660a ===
