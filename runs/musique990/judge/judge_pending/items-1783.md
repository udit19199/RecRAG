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

=== ITEM id=e534dde8d1e9ec6a ===
Gold sentences and facts:
Sentence 0: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 0.0: Warner Bros. Records has the parent company Warner Music Group.
  Fact 0.1: Warner Bros. Records was founded March 19, 1958.
  Fact 0.2: Warner Bros. Records was founded 60 years ago (1958-03-19).
  Fact 0.3: Warner Bros. Records was founded by James Conkling.
  Fact 0.4: In the US, Warner Bros. Records is self-distributed.
  Fact 0.5: Outside the US, Warner Bros. Records is distributed by WEA International.
  Fact 0.6: Rhino Entertainment Company distributes Warner Bros. Records re-issues.
  Fact 0.7: The genre of Warner Bros. Records is various.
  Fact 0.8: The country of origin of Warner Bros. Records is the United States.
  Fact 0.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 0.10: The official website of Warner Bros. Records is warnerbrosrecords.com.
Sentence 1: Nicolette by Nicolette Larson was released by Warner Bros. Records in 1978. It reached #15 on the US pop charts and #1 in Canada and was certified Gold in both markets.
  Fact 1.0: Nicolette by Nicolette Larson was released by Warner Bros. Records in 1978.
  Fact 1.1: Nicolette reached #15 on the US pop charts.
  Fact 1.2: Nicolette reached #1 in Canada.
  Fact 1.3: Nicolette was certified Gold in the US and in Canada.
Sentence 2: Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances during Young's yearly appearances at Farm Aid benefit concerts.
  Fact 2.0: Neil Young recorded the song for his 1978 album Comes a Time.
  Fact 2.1: Nicolette Larson provided harmony vocals on Neil Young's recording of the song for Comes a Time.
  Fact 2.2: Neil Young recorded the song on The Band's The Last Waltz.
  Fact 2.3: The song has received significant airplay over album oriented rock radio stations.
  Fact 2.4: The song has received significant airplay over classic rock radio stations.
  Fact 2.5: The song has become part of Neil Young's concert repertoire.
  Fact 2.6: The song has had featured performances during Young's yearly appearances at Farm Aid benefit concerts.

Retrieved items:
<item 1>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 1>

<item 2>
Old Ways
Old Ways is the 14th studio album by Canadian musician and singer-songwriter Neil Young, released on August 12, 1985 on Geffen Records.
</item 2>

<item 3>
Crazy Horse (band)
Crazy Horse is an American rock band best known for their association with Neil Young. Beginning in 1969 and continuing to the present day, they have been
co-credited on a number of Young's albums, with 11 studio albums and numerous live albums being billed as by Neil Young and Crazy Horse. They have also released
six studio albums of their own, issued between 1971 and 2009.
</item 3>

<item 4>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 4>

<item 5>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 5>

<item 6>
Sons of the Never Wrong
The Sons of the Never Wrong is a Chicago-based singer/songwriter folk music trio founded in 1992. Current band members are Bruce Roper, Deborah Lader (since
1998), and Sue Demel.
</item 6>

<item 7>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 7>

<item 8>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 8>

<item 9>
Sonic Youth Recordings
Sonic Youth Recordings (sometimes referred to as SYR) is a record label established by American alternative rock band Sonic Youth in 1996. SYR was set up to
allow the band to release records by themselves and their friends without the commercial pressures of a major label. As a result, the work on this label tends
towards free improvisation and experimental music.
</item 9>

<item 10>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 10>
=== END ITEM id=e534dde8d1e9ec6a ===

=== ITEM id=1bf63a406bdf9256 ===
Gold sentences and facts:
Sentence 0: Kuhinjica (Serbian Cyrillic: Кухињица) is a popular culinary magazine in Serbia, published by Scorpion production. The first issue came out in April 2007. Besides the magazine, there are also a TV serial and a web site with more than 15.000 recipes.
  Fact 0.0: Kuhinjica (Serbian Cyrillic: Кухињица) is a popular culinary magazine in Serbia.
  Fact 0.1: Kuhinjica is published by Scorpion production.
  Fact 0.2: The first issue of Kuhinjica came out in April 2007.
  Fact 0.3: Besides the magazine, Kuhinjica also has a TV serial.
  Fact 0.4: Besides the magazine, Kuhinjica also has a web site with more than 15.000 recipes.
Sentence 1: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 1.0: Media in Pristina have followed all elections held in Kosova.
  Fact 1.1: A great impact was noted in the Kosova local elections of 2013.
  Fact 1.2: Media in Pristina dedicated most of their time in the 2013 Kosova local elections to political debates, advertisements and political parties' programs.
Sentence 2: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 2.0: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 2.1: Serbian is the official language of Serbia.
  Fact 2.2: Serbian is co-official in the territory of Kosovo.
  Fact 2.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 2.4: Serbian is a recognized minority language in Montenegro.
  Fact 2.5: Serbian is spoken by the relative majority of the population in Montenegro.
  Fact 2.6: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.

Retrieved items:
<item 1>
Andrićev Venac
Andrićev Venac (; ) is a street and the surrounding urban neighborhood of Belgrade, the capital of Serbia. It is located in Belgrade's municipality of Stari
Grad. As the official seat of the President of Serbia is located in it, it became synonymous for the politics of the president.
</item 1>

<item 2>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 2>

<item 3>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 3>

<item 4>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 4>

<item 5>
Music of the Old Serbia
Music of the Old Serbia is a debut vinyl album by Ensemble Renaissance, released in 1983 on the PGP RTB label (also released as an audio cassette). It is also
Ensemble's first album with early music of Serbia. They will revisit the theme of Serbian Medieval songs and dances on the Roots of the Balkan, and some of the
material from this album will be remastered on the Music of Old Serbia - Chants from 14th to the 18th century dedicated exclusively to the Medieval Serbian
chant.
</item 5>

<item 6>
San Marino–Serbia relations
San Marino has an embassy in Belgrade while Serbia covers San Marino from an embassy in Rome. The Ambassador of San Marino to Serbia is Ubaldo Livolsi. The
Ambassador of Serbia to Italy accredited on non-residential basis to San Marino is Sanda Rašković Ivić. Ambassador Livolsi presented his Letters of Credence on
February 2, 2005.
</item 6>

<item 7>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 7>

<item 8>
Kuhinjica
Kuhinjica (Serbian Cyrillic: Кухињица) is a popular culinary magazine in Serbia, published by Scorpion production. The first issue came out in April 2007.
Besides the magazine, there are also a TV serial and a web site with more than 15.000 recipes.
</item 8>

<item 9>
Donja Borina
Donja Borina () is a village in Serbia. It is situated in the Mali Zvornik municipality, in the Mačva District of Central Serbia. The village has a Serb ethnic
majority and its population was 1,731 in 2002.
</item 9>

<item 10>
Banja Monastery
Banja Monastery () is a Serbian Orthodox Monastery located near Priboj, Serbia. Monastery Banja presents Cultural Monument of Exceptional Importance in Serbia.
</item 10>
=== END ITEM id=1bf63a406bdf9256 ===

=== ITEM id=7349423c2ec665b1 ===
Gold sentences and facts:
Sentence 0: Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
  Fact 0.0: Western Islands is the publishing arm of the John Birch Society.
  Fact 0.1: Western Islands is located in Appleton, Wisconsin, USA.
  Fact 0.2: The John Birch Society has its headquarters in Appleton, Wisconsin, USA.
Sentence 1: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 1.0: Quinn was born in Green Bay, Wisconsin.
  Fact 1.1: Quinn was a realtor.
  Fact 1.2: Quinn served on the Green Bay Common Council.
  Fact 1.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 1.4: Quinn served on the local Board of Education.
  Fact 1.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 1.6: Quinn was a Republican.
Sentence 2: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 2.0: Pulaski High School is a public high school in Pulaski, Wisconsin.
  Fact 2.1: Pulaski High School is in Brown County, Wisconsin.
  Fact 2.2: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 2.3: Pulaski High School serves students in grades 9 through 12.
  Fact 2.4: The mascot of Pulaski High School is the Red Raider.
Sentence 3: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 3.0: John C. Petersen was born on November 2, 1842.
  Fact 3.1: John C. Petersen died on July 10, 1887.
  Fact 3.2: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 3.3: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 3.4: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 3.5: John C. Petersen was re-elected the next year as a 'Greenback Democrat.'
  Fact 3.6: John C. Petersen was opposed in the re-election by a Democrat.

Retrieved items:
<item 1>
Southampton
Southampton (i/saʊθˈæmptən, -hæmptən/) is the largest city in the ceremonial county of Hampshire on the south coast of England, and is situated 75 miles (121
km) south-west of London and 19 miles (31 km) north-west of Portsmouth. Southampton is a major port and the closest city to the New Forest. It lies at the
northernmost point of Southampton Water at the confluence of the River Test and River Itchen, with the River Hamble joining to the south of the urban area. The
city, which is a unitary authority, has an estimated population of 253,651. The city's name is sometimes abbreviated in writing to "So'ton" or "Soton", and a
resident of Southampton is called a Sotonian.
</item 1>

<item 2>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 2>

<item 3>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 3>

<item 4>
North Island College
North Island College (NIC) is a community college located primarily on Vancouver Island, British Columbia, Canada. NIC facilities include four campuses and
three centres serving a population of 157,000 and a geographic region of 80,000 square kilometers.
</item 4>

<item 5>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 5>

<item 6>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 6>

<item 7>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 7>

<item 8>
Estonia
The capital of Danish Estonia (Danish: Hertugdømmet Estland) was Reval (Tallinn), founded at the place of Lyndanisse after the invasion of 1219. The Danes built
the fortress of Castrum Danorum at Toompea Hill. Estonians still call their capital "Tallinn", which according to legend derives from Taani linna (meaning
Danish town or castle). Reval was granted Lübeck city rights (1248) and joined the Hanseatic League. Even today, Danish influence can be seen in heraldic
symbols. The Danish cross is on the city of Tallinn's coat of arms, and Estonia's coat of arms displays three lions similar to those found on the Danish coat of
arms.
</item 8>

<item 9>
Cayman Islands
The Cayman Islands (/ ˈkeɪmən / or / keɪˈmæn /) is an autonomous British Overseas Territory in the western Caribbean Sea. The 264 - square - kilometre (102 -
square - mile) territory comprises the three islands of Grand Cayman, Cayman Brac and Little Cayman located south of Cuba, northeast of Costa Rica, north of
Panama, east of Mexico and northwest of Jamaica. Its population is approximately 60,765, and its capital is George Town.
</item 9>

<item 10>
The World (archipelago)
The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a
world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from
Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was
originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist
companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
</item 10>

<item 11>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 11>

<item 12>
Washington Capitals
The Washington Capitals are a professional ice hockey team based in Washington, D.C. They are members of the Metropolitan Division of the Eastern Conference of
the National Hockey League (NHL). The Capitals are owned by Monumental Sports & Entertainment, headed by Ted Leonsis. From 1974 to 1997 the Capitals played
their home games at the Capital Centre, in Landover, Maryland (a suburb of Washington, D.C.). In 1997 the team moved to the arena now called Capital One Arena,
their present home arena in Washington, D.C.
</item 12>

<item 13>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 13>

<item 14>
San Juan, Puerto Rico
San Juan is located along the north - eastern coast of Puerto Rico. It lies south of the Atlantic Ocean; north of Caguas and Trujillo Alto; east of and
Guaynabo; and west of Carolina. The city occupies an area of 76.93 square miles (199.2 km), of which, 29.11 square miles (75.4 km) (37.83%) is water. San Juan's
main water bodies are San Juan Bay and two natural lagoons, the Condado and San José.
</item 14>

<item 15>
Capital of the Netherlands
Although the proper legal status of Amsterdam as capital of the Netherlands is of recent date, the city has been uniformly recognised as capital ever since
1814. This is partly because it is a Royal City, used not only for the inauguration of kings, but also for royal weddings (note though that royal burials take
place in Delft), and also because of its dominant position in Dutch history. From the end of the 16th century the city grew rapidly to become the largest and
most powerful city in the Netherlands and the main centre of trade, commerce, finance and culture.
</item 15>

<item 16>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 16>

<item 17>
Watson Island (British Columbia)
Watson Island is an island in the Queen Charlotte Strait region of the Central Coast of British Columbia, Canada, located to the north of North Broughton Island
in the entrance to Mackenzie Sound.
</item 17>

<item 18>
Horicon, New York
Horicon is a town in Warren County, New York, United States. It is part of the Glens Falls Metropolitan Statistical Area. Horicon's population was 1,389 at the
2010 census.
</item 18>

<item 19>
Pine Island (Ontario)
Pine Island is an island of Northern Ontario, Canada, in the northwestern portion of Lake Huron, near the mouth of the St. Marys River, which connects Lake
Huron with Lake Superior. It has a mix of year-round and seasonal (cottage) residents. Some of them live near the island; and some of those neighbors live on
other smaller islands nearby. During the night, a nearby lighthouse blinks with an interval of approximately 3 seconds. The lighthouse is located on Matthew's
Island, used seasonally by the Matthew's family. This island is geographically close to St. Joseph Island.
</item 19>

<item 20>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 20>

<item 21>
List of capitals in the United States
Washington, D.C. is the current federal capital city of the United States, as it has been since 1800. Each U.S. state has its own capital city, as do many of
its Insular areas. Historically, most states have not changed their capital city since becoming a state, but the capital cities of their respective preceding
colonies, territories, kingdoms, and republics typically changed multiple times. There have also been other governments within the current borders of the United
States with their own capitals, such as the Republic of Texas, Native American nations, and other unrecognized governments.
</item 21>

<item 22>
Kaunas County
Kaunas County () is one of ten counties of Lithuania. It is in the centre of the country, and its capital is Kaunas. On 1 July 2010, the county administration
was abolished .
</item 22>

<item 23>
Clashmore
Clashmore (Irish "Clais Mhór") is a village in west County Waterford, Ireland. The village and surrounding district are very low lying, as the name Clais Mór
--- "The great hollow or trench" --- implies; elsewhere the land is rather hilly. It is also a parish in the Roman Catholic Diocese of Waterford and Lismore.
</item 23>

<item 24>
Capital Bars
Capital Bars plc (formerly known as Break for the Border Group plc) is an Irish leisure company based in Dublin. Its core business is the acquisition,
development and operation of bars, hotels and restaurants, all based in Dublin city centre. Brothers Desmond and Liam O'Dwyer control the company as Joint
Managing Directors. After acquiring Capital Bars in 2001, the O’Dwyers took the company private the following year.
</item 24>

<item 25>
Districts of Sierra Leone
The provinces of Sierra Leone are divided into 14 districts. The Western Area is divided into two districts. Sierra Leone's capital Freetown is located in the
Western Area of the country and its makes up the Western Area Urban District. One traditional leader from each district occupies a seat in Sierra Leone's
parliament. Each one of Sierra Leone's fourteen administrative districts (with the exception of the Western Area Urban District) is governed by a directly
elected district council headed by a council chairman. The national capital Freetown, which makes up the Western Area Urban District, is governed by a directly
elected city council headed by a mayor.
</item 25>

<item 26>
Holcomb, Washington
Holcomb is a small unincorporated community on Highway 6 in Pacific County, Washington, United States, about 6 miles southeast of Raymond. It was founded as a
stop on the Northern Pacific Railroad line and named after a company official.
</item 26>

<item 27>
East Redonda Island
East Redonda Island is a coastal island in British Columbia, Canada, part of the Discovery Islands archipelago. It lies just to the north of Desolation Sound
Marine Park, which is located off the north end of the Malaspina Peninsula at the mouth of Toba Inlet within Electoral Area C of the Strathcona Regional
District.
</item 27>

<item 28>
New York City
Many Fortune 500 corporations are headquartered in New York City, as are a large number of foreign corporations. One out of ten private sector jobs in the city
is with a foreign company. New York City has been ranked first among cities across the globe in attracting capital, business, and tourists. This ability to
attract foreign investment helped New York City top the FDi Magazine American Cities of the Future ranking for 2013.
</item 28>

<item 29>
Washington (state)
Washington (/ ˈwɒʃɪŋtən / (listen)) is a state in the Pacific Northwest region of the United States. Named after George Washington, the first President of the
United States, the state was made out of the western part of the Washington Territory, which had been ceded by Britain in 1846 in accordance with the Oregon
Treaty in the settlement of the Oregon boundary dispute. It was admitted to the Union as the 42nd state in 1889. Olympia is the state capital. Washington is
sometimes referred to as Washington State or the State of Washington to distinguish it from Washington, D.C., the capital of the U.S., which is often shortened
to Washington.
</item 29>

<item 30>
Isles of Scilly
The population of all the islands at the 2011 census was 2,203. Scilly forms part of the ceremonial county of Cornwall, and some services are combined with
those of Cornwall. However, since 1890, the islands have had a separate local authority. Since the passing of the Isles of Scilly Order 1930, this authority has
had the status of a county council and today is known as the Council of the Isles of Scilly.
</item 30>

<item 31>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 31>

<item 32>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 32>

<item 33>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 33>

<item 34>
Smith Island, Maryland
Smith Island is an island on the Chesapeake Bay, on the border of Maryland and Virginia territorial waters in the United States.
</item 34>

<item 35>
Rock Island (Nunavut)
Rock Island is an uninhabited island in the Qikiqtaaluk Region of Nunavut, Canada. It is located in Davis Strait, southeast of Baffin Island's Cumberland
Peninsula and north of Auyuittuq National Park Reserve. Other islands in the immediate vicinity include Kekertaluk Island, Nedlukseak Island, Nudlung Island,
Pilektuak Island, and Satigsun Island.
</item 35>

<item 36>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 36>

<item 37>
Southampton
The status of the town was changed by a later charter of Charles I by at once the formal separation from Portsmouth and the recognition of Southampton as a
county, In the charter dated 27 June 1640 the formal title of the town became 'The Town and County of the Town of Southampton'. These charters and Royal Grants,
of which there were many, also set out the governance and regulation of the town and port which remained the 'constitution' of the town until the local
government organisation of the later Victorian period which from about 1888 saw the setting up of County Councils across England and Wales and including
Hampshire County Council who now took on some of the function of Government in Southampton Town. In this regime, The Town and County of the Town of Southampton
also became a county borough with shared responsibility for aspects of local government. On 24 February 1964 the status changed again by a Charter of Elizabeth
II, creating the City and County of the City of Southampton.
</item 37>

<item 38>
Port Blair
Port Blair (pronunciation (help info)) is the capital of the Andaman and Nicobar Islands, a union territory of India situated in the Bay of Bengal. It is also
the local administrative sub-division (tehsil) of the islands, the headquarters for the district of South Andaman, and is the territory's only notified town. It
houses the headquarters of the Andaman and Nicobar Police and the Andaman and Nicobar Command, the first integrated tri-command of the armed forces of India.
</item 38>

<item 39>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 39>

<item 40>
Western Region (Ghana)
The Western Region is located in south Ghana, spreads from the Ivory Coast border in the west to the Central region in the east, includes the capital and large
twin city of Sekondi - Takoradi on the coast, coastal Axim, and a hilly inland area including Elubo. It includes Ghana's southernmost location, Cape Three
Points, where crude oil was discovered in commercial quantities in June 2007. The Western Region enjoys a long coastline that stretches from South Ghana's
border with Ivory Coast to the Western region's boundary with the Central Region on the east.
</item 40>

<item 41>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 41>

<item 42>
North Holland
The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of
North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
</item 42>

<item 43>
New York City
New York City is located on one of the world's largest natural harbors, and the boroughs of Manhattan and Staten Island are (primarily) coterminous with islands
of the same names, while Queens and Brooklyn are located at the west end of the larger Long Island, and The Bronx is located at the southern tip of New York
State's mainland. This situation of boroughs separated by water led to the development of an extensive infrastructure of bridges and tunnels. Nearly all of the
city's major bridges and tunnels are notable, and several have broken or set records.
</item 43>

<item 44>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 44>

<item 45>
John, King of England
John remained Lord of Ireland throughout his reign. He drew on the country for resources to fight his war with Philip on the continent. Conflict continued in
Ireland between the Anglo-Norman settlers and the indigenous Irish chieftains, with John manipulating both groups to expand his wealth and power in the country.
During Richard's rule, John had successfully increased the size of his lands in Ireland, and he continued this policy as king. In 1210 the king crossed into
Ireland with a large army to crush a rebellion by the Anglo-Norman lords; he reasserted his control of the country and used a new charter to order compliance
with English laws and customs in Ireland. John stopped short of trying to actively enforce this charter on the native Irish kingdoms, but historian David
Carpenter suspects that he might have done so, had the baronial conflict in England not intervened. Simmering tensions remained with the native Irish leaders
even after John left for England.
</item 45>

<item 46>
Tallahassee, Florida
Tallahassee / ˌtæləˈhæsi / is the capital of the U.S. state of Florida. It is the county seat and only incorporated municipality in Leon County. Tallahassee
became the capital of Florida, then the Florida Territory, in 1824. In 2016, the population was 190,894, making it the 7th - largest city in the U.S state of
Florida, and the 126th - largest city in the United States. The population of the Tallahassee metropolitan area was 379,627 as of 2016. Tallahassee is the
largest city in the Florida Panhandle region, and the main center for trade and agriculture in the Florida Big Bend and Southwest Georgia regions.
</item 46>

<item 47>
Cork (city)
While local government in Ireland has limited powers in comparison with other countries, the council has responsibility for planning, roads, sanitation,
libraries, street lighting, parks, and a number of other important functions. Cork City Council has 31 elected members representing six electoral wards. The
members are affiliated to the following political parties: Fine Gael (5 members), Fianna Fáil (10 members), Sinn Féin (8 members), Anti-Austerity Alliance (3
members), Workers' Party (1 member), Independents (4 members). Certain councillors are co-opted to represent the city at the South-West Regional Authority. A
new Lord Mayor of Cork is chosen in a vote by the elected members of the council under a D'Hondt system count.
</item 47>

<item 48>
51st state
Other less likely contenders are Guam and the United States Virgin Islands, both of which are unincorporated organized territories of the United States. Also,
the Northern Mariana Islands and American Samoa, an unorganized, unincorporated territory, could both attempt to gain statehood. Some proposals call for the
Virgin Islands to be admitted with Puerto Rico as one state (often known as the proposed "Commonwealth of Prusvi", for Puerto Rico/U.S. Virgin Islands, or as
"Puerto Virgo"), and for the amalgamation of U.S. territories or former territories in the Pacific Ocean, in the manner of the "Greater Hawaii" concept of the
1960s. Guam and the Northern Mariana Islands would be admitted as one state, along with Palau, the Federated States of Micronesia, and the Marshall Islands
(although these latter three entities are now separate sovereign nations, which have Compact of Free Association relationships with the United States).
</item 48>

<item 49>
St. John's, Newfoundland and Labrador
St. John's served as the capital city of the Colony of Newfoundland and the Dominion of Newfoundland before Newfoundland became Canada's tenth province in 1949.
The city now serves as the capital of Newfoundland and Labrador, therefore the provincial legislature is located in the city. The Confederation Building,
located on Confederation Hill, is home to the House of Assembly along with the offices for the Members of the House of Assembly (MHAs) and Ministers. The city
is represented by ten MHAs, four who are members of the governing Progressive Conservative Party, three that belong to the New Democratic Party (NDP), and three
that belong to the Liberal Party. Lorraine Michael, leader of the NDP since 2006, represents the district of Signal Hill-Quidi Vidi.
</item 49>

<item 50>
New Amsterdam
New Amsterdam (Dutch: Nieuw Amsterdam) was a 17th - century Dutch settlement established at the southern tip of Manhattan Island that served as the seat of the
colonial government in New Netherland. The factorij became a settlement outside Fort Amsterdam. The fort was situated on the strategic southern tip of the
island of Manhattan and was meant to defend the fur trade operations of the Dutch West India Company in the North River (Hudson River). In 1624, it became a
provincial extension of the Dutch Republic and was designated as the capital of the province in 1625.
</item 50>
=== END ITEM id=7349423c2ec665b1 ===

=== ITEM id=ed72fe353524558d ===
Gold sentences and facts:
Sentence 0: Pakistan's estimated population as of August 25, 2017 was 207.77 million people, making it the world's fifth-most - populous country, just behind Indonesia and slightly ahead of Brazil. During 1950 -- 2011, Pakistan's urban population expanded over sevenfold, while the total population increased by over fourfold. In the past, the country's population had a relatively high growth rate that has been changed by moderate birth rates. Between 1998 - 2017, the average population growth rate stood at 2.40%.
  Fact 0.0: Pakistan's estimated population as of August 25, 2017 was 207.77 million people.
  Fact 0.1: Pakistan is the world's fifth-most-populous country.
  Fact 0.2: Pakistan is just behind Indonesia in population.
  Fact 0.3: Pakistan is slightly ahead of Brazil in population.
  Fact 0.4: During 1950-2011, Pakistan's urban population expanded over sevenfold.
  Fact 0.5: During 1950-2011, Pakistan's total population increased by over fourfold.
  Fact 0.6: In the past, Pakistan's population had a relatively high growth rate.
  Fact 0.7: Pakistan's relatively high past growth rate has been changed by moderate birth rates.
  Fact 0.8: Between 1998-2017, Pakistan's average population growth rate stood at 2.40%.
Sentence 1: Bedari, a Pakistani Urdu black and white film, was a classic melodious film of 1956.This film had an identical plot and the songs like Indian film Jagriti (1954), with replacement of some words, and music were taken directly from Jagriti as well. Rattan Kumar (Syed Nazir Ali), who had moved to Pakistan with his family, acted in Bedari also. When 'Bedari' was released in Pakistan in 1956, it too made fabulous business in the first few weeks of exhibition. However, it dawned upon the Pakistani cinemagoers that they were watching a plagiarized film. There was a mass uproar that caused public demonstrations against exhibition of the plagiarized film. The Censor Board of Pakistan immediately put a ban on this film.
  Fact 1.0: Bedari is a Pakistani Urdu black and white film.
  Fact 1.1: Bedari was a classic melodious film of 1956.
  Fact 1.2: Bedari had an identical plot to the Indian film Jagriti (1954).
  Fact 1.3: Bedari had songs like those of the Indian film Jagriti (1954), with replacement of some words.
  Fact 1.4: Bedari's music was taken directly from Jagriti.
  Fact 1.5: Rattan Kumar (Syed Nazir Ali) had moved to Pakistan with his family.
  Fact 1.6: Rattan Kumar acted in Bedari.
  Fact 1.7: Bedari was released in Pakistan in 1956.
  Fact 1.8: Bedari made fabulous business in the first few weeks of exhibition in Pakistan.
  Fact 1.9: Pakistani cinemagoers realized they were watching a plagiarized film.
  Fact 1.10: There was a mass uproar that caused public demonstrations against exhibition of the plagiarized film.
  Fact 1.11: The Censor Board of Pakistan immediately put a ban on Bedari.

Retrieved items:
<item 1>
Dergajen
Dergajen (or "Derge Agen") is a Tigrayan tabia (municipality) located 19 kilometers east of Kwiha, Ethiopia. The administrative center of the tabia is located
in the village of Aragure. A weekly market is organized in Aragure. According to the 2007 census, 9524 people were living in the tabia, which results in a
population density of 68 inhabitants per square kilometer.
</item 1>

<item 2>
Demographics of Pakistan
Pakistan's estimated population as of August 25, 2017 was 207.77 million people, making it the world's fifth-most - populous country, just behind Indonesia and
slightly ahead of Brazil. During 1950 -- 2011, Pakistan's urban population expanded over sevenfold, while the total population increased by over fourfold. In
the past, the country's population had a relatively high growth rate that has been changed by moderate birth rates. Between 1998 - 2017, the average population
growth rate stood at 2.40%.
</item 2>

<item 3>
Sang Divar
Sang Divar (, also Romanized as Sang Dīvār; also known as Sangetown, Sangīfān, and Sangyufan) is a village in Hezarmasjed Rural District, in the Central
District of Kalat County, Razavi Khorasan Province, Iran. At the 2006 census, its population was 220, in 50 families.
</item 3>

<item 4>
Bordalba
Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92
inhabitants.
</item 4>

<item 5>
Bergen, North Dakota
Bergen is a city in McHenry County, North Dakota, United States. The population was just 7 at the 2010 Census. It is part of the Minot Micropolitan Statistical
Area. Bergen was founded in 1905 and named after Bergen, Norway.
</item 5>

<item 6>
Saudi Arabia
As of 2017, the population is 33 million. The state's official language is Arabic.
</item 6>

<item 7>
Bedari
Bedari, a Pakistani Urdu black and white film, was a classic melodious film of 1956.This film had an identical plot and the songs like Indian film Jagriti
(1954), with replacement of some words, and music were taken directly from Jagriti as well. Rattan Kumar (Syed Nazir Ali), who had moved to Pakistan with his
family, acted in Bedari also. When 'Bedari' was released in Pakistan in 1956, it too made fabulous business in the first few weeks of exhibition. However, it
dawned upon the Pakistani cinemagoers that they were watching a plagiarized film. There was a mass uproar that caused public demonstrations against exhibition
of the plagiarized film. The Censor Board of Pakistan immediately put a ban on this film.
</item 7>

<item 8>
Seria, Belait
Seria is a mukim in the Belait District of Brunei. It is about 169 square kilometres in size. It is located in the north-west of the Belait District, bordering
the South China Sea to the north, Mukim Liang to the east, Mukim Labi to the south-east, Mukim Kuala Balai to the south and Mukim Kuala Belait to the west. It
has over 27,000 residents made up of various races, including Malays and Chinese. There is also a Nepalese community in Seria, made up of members of the British
Army's Brigade of Gurkhas. The British Army occupies two camps in Seria since the 1960s, known as the Medicina Lines and the Tuker Lines. As of March 2007, the
"Penghulu" of "Mukim" Seria is Awang Haji Jamail bin Haji Linap who was elected to the office on 12 March 2006.
</item 8>

<item 9>
Ethiopia
Ethiopia's population has grown from 33.5 million in 1983 to 87.9 million in 2014. The population was only about 9 million in the 19th century. The 2007
Population and Housing Census results show that the population of Ethiopia grew at an average annual rate of 2.6% between 1994 and 2007, down from 2.8% during
the period 1983–1994. Currently, the population growth rate is among the top ten countries in the world. The population is forecast to grow to over 210 million
by 2060, which would be an increase from 2011 estimates by a factor of about 2.5.
</item 9>

<item 10>
Demsa
Demsa is a Local Government Area of Adamawa State, Nigeria with headquarters located in Demsa. Demsa lies on the Benue River. Population is 180,251. It is
inhabited by ethnic groups such as the Bachama, Batta, Yandang, Bille, Mbula, Maya, Bare and fulani.
</item 10>

<item 11>
San Diego
As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400
people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9
people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino,
2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai).
</item 11>

<item 12>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 12>

<item 13>
Bhotewodar
Bhotewodar,one of the main cities of Lamjung District. which is identified as the gateway of East Lamjung lies in the Gandaki zone, Nepal.It was named as
Bhotewodar as there was a cave (odhar) in this place where Bhotais used to take shelter during the winter time and used to sell their goods. So,it was named as
Bhotewodar later. It has three government schools and three private boarding schools. Bhakti Namuna Higher Secondary School was established in 2024 B.S.
Students can get education up to diploma level herein. It has got all kind of facilities like electricity, transportation, communication, health and so on. The
climate is very fine to settle. It lies near the Marsyangdi river. It has Middle Marsyangdi Hydropower House. Newars are the first inhabitants of this place.
Later on people from gurung community,Brahmin community chhetri community also have settled here. At the time of the 2001 Nepal census it had a population of
5897.
</item 13>

<item 14>
Badamlı
Badamlı (also, Badamly) is a village and municipality in the Shahbuz District of Nakhchivan, Azerbaijan. It is located 14 km in the west from the district
center. Its population is busy with gardening and animal husbandry. There are secondary school, culture house, library and hospital in the village. It has a
population of 1,101. There were the ram stone sculptures of the Middle Ages in the cemetery of its territory.
</item 14>

<item 15>
Dila, Ethiopia
Dilla () is a market town and separate woreda in southern Ethiopia. The administrative center of the Gedeo Zone in the Southern Nations, Nationalities, and
Peoples Region (SNNPR), it is located on the main road from Addis Ababa to Nairobi. The town has a longitude and latitude of , with an elevation of 1570 meters
above sea level. It was part of Wenago woreda and is currently surrounded by Dila Zuria woreda.
</item 15>

<item 16>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 16>

<item 17>
Harrisburg, South Dakota
As of the census of 2010, there were 4,089 people, 1,423 households, and 1,133 families residing in the city. The population density was 1,648.8 inhabitants per
square mile (636.6/km2). There were 1,507 housing units at an average density of 607.7 per square mile (234.6/km2). The racial makeup of the city was 96.8%
White, 0.5% African American, 0.2% Native American, 0.3% Asian, 0.2% from other races, and 2.0% from two or more races. Hispanic or Latino of any race were 1.3%
of the population.
</item 17>

<item 18>
Berhale (woreda)
Berahle is one of the woredas in the Afar Region of Ethiopia. Part of the Administrative Zone 2, Berahle's territory includes part of the Afar Depression. This
woreda is bordered on the south by Afdera and Abala, on the southwest by the Tigray Region, on the west by Koneba, on the north by Dallol, and on the northeast
by Eritrea. Towns in Berahle include Berhale and Tiyarabora.
</item 18>

<item 19>
Sandasar
Sandasar is a village and union council (an administrative subdivision) of Mansehra District in the Khyber Pakhtunkhwa Province of Pakistan. It is located in
the south of the district and lies to the west of the district capital Mansehra.
</item 19>

<item 20>
Darial, Pakistan
Darial is a town in the Islamabad Capital Territory of Pakistan. It is located at 33° 23' 35N 73° 19' 45E with an altitude of 494 metres (1624 feet).
</item 20>
=== END ITEM id=ed72fe353524558d ===
