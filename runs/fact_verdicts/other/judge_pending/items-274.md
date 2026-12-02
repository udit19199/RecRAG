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

=== ITEM id=cef641916af15968 ===
Gold sentences and facts:
Sentence 0: Marc Rosset (born 7 November 1970) is a former professional tennis player from Switzerland who is best remembered for winning the men's singles gold medal at the 1992 Olympic Games.
  Fact 0.0: Marc Rosset was born on 7 November 1970.
  Fact 0.1: Marc Rosset is a former professional tennis player.
  Fact 0.2: Marc Rosset is from Switzerland.
  Fact 0.3: Marc Rosset is best remembered for winning the men's singles gold medal at the 1992 Olympic Games.
Sentence 1: Maksim "Max" Mirnyi (Belarusian: Максім Мікалаевіч Мірны ] ) (Russian: Максим Николаевич Мирный ] ) (born 6 July 1977, in Minsk) is a Belarusian professional tennis player.
  Fact 1.0: Maksim Mirnyi, also known as Max Mirnyi, was born on 6 July 1977 in Minsk.
  Fact 1.1: Maksim Mirnyi's Belarusian name is Максім Мікалаевіч Мірны.
  Fact 1.2: Maksim Mirnyi's Russian name is Максим Николаевич Мирный.
  Fact 1.3: Maksim Mirnyi is a Belarusian professional tennis player.

Retrieved items:
<item 1>
2001 Milan Indoor – Singles
Marc Rosset was the defending champion at the Milan Indoor tennis tournament but lost in the second round to Greg Rusedski.
</item 1>

<item 2>
Victoria Azarenka career statistics
This is a list of the main career statistics of Belarusian professional tennis player, Victoria Azarenka.

 To date, Azarenka has won twenty WTA singles titles including two grand slam singles titles, six WTA Premier Mandatory singles titles and three WTA Premier 5
singles titles.

 She was also the runner-up at the 2011 WTA Tour Championships, 2012 US Open and 2013 US Open.

 Among other achievements, Azarenka was the bronze medalist in women's singles and Gold medalist in mixed doubles with her compatriot, Max Mirnyi at the 2012
London Olympics.
</item 2>

<item 3>
Hicham Arazi
Hicham Arazi (Arabic: هشام أرازي‎ ‎ ; born 19 October 1973) is a former male tennis player from Morocco.

 He played professionally from 1993 to the end of 2007.

 The left-hander reached his career-high ATP Tour singles ranking of world No. 22 on November 5, 2001.

 During his career, Arazi captured one singles title, in Casablanca.

 "The Moroccan Magician" reached the quarter-finals of the Australian Open twice and the French Open twice.

 As well as the aforementioned nickname, some tennis analysts called him "The Moroccan McEnroe" due to his talent - he played with incredible touch, and often
enjoyed the support of the crowd even when not at home.

 He led Patrick Rafter, winner of the US Open in 1997 and 1998, two sets to love during the first round of the latter tournament.

 In the third set he was upset with several line calls, telling umpire Norm Chryst to "get out of here", which sparked the beginning of Arazi's meltdown (and
Rafter's comeback).
</item 3>

<item 4>
Martin Legner
Martin Legner (born December 17, 1961 in Tyrol) is a professional Austrian wheelchair tennis player who has been ranked number one for wheelchair doubles.

 Legner has won the Australian Open doubles title four times with Robin Ammerlaan since 2000, and has won eight doubles titles.

 Six of them are Australian Open Titles, the other two being French Open titles.

 He has won one French Open and one Australian Open singles title.

 He has represented his country at every Summer Paralympics since 1992, and has competed in both singles and doubles at all of those Games.

 His favorite surfaces are clay and hard court.

 As of April 7, 2007 his highest singles rank was number three.

 Also of that date, he was ranked number six for singles and doubles.

 His wheelchair is manufactured by Kronbickler.

 Legner is a fan of Bob Marley, and listens to his music aside from tennis.
</item 4>

<item 5>
Marc Rosset
Marc Rosset (born 7 November 1970) is a former professional tennis player from Switzerland who is best remembered for winning the men's singles gold medal at
the 1992 Olympic Games.

 He also won one Grand Slam doubles title at the French Open in 1992 partnering compatriot Jakob Hlasek.
</item 5>

<item 6>
2009 Roger Federer tennis season
Roger Federer won two Majors in 2009, the French Open, defeating Robin Söderling in the final, and the Wimbledon Championships with a victory over Andy Roddick.

 In addition, Federer made two other Grand Slam finals, Australian Open losing to Rafael Nadal, and the US Open, losing to Juan Martín del Potro.

 Federer went on to win two other Master Series 1000 tournaments: in Madrid over Rafael Nadal, and in Cincinnati over Novak Djokovic.

 He lost in one 500 level event final in Basel to Djokovic.

 During the year, Federer completed the Career Grand Slam by winning his first French Open title, and won a record fifteenth Grand Slam singles title, one more
than Pete Sampras' mark of fourteen.
</item 6>

<item 7>
Andrea Hlaváčková
Andrea Hlaváčková (] ; born 10 August 1986) is a professional tennis player from the Czech Republic.

 Her highest singles ranking is world No. 58, which she reached in September 2012, and her highest doubles ranking is No. 3, reached on 22 October 2012.

 In her career, Hlaváčková has won 22 WTA doubles titles, as well as 19 ITF doubles and eight ITF singles titles.

 She has won two Grand Slam doubles titles, the 2011 French Open and the 2013 US Open, both times partnered with Lucie Hradecká.

 The pair are also the 2012 Olympic silver medallists.

 Hlaváčková was part of the winning Czech team in Fed Cup 2012 and also won the mixed doubles title at the 2013 US Open paired with Max Mirnyi.
</item 7>

<item 8>
Marat Safin
Marat Mubinovich Safin (Russian: Мара́т Муби́нович Са́фин ; ] , Tatar: Марат Мөбин улы Сафин "Marat Möbin uğlı Safin" ; born 27 January 1980) is a Russian
politician and retired professional tennis player.

 He achieved the Association of Tennis Professionals (ATP) world No. 1 singles ranking on November 20, 2000.

 Nobody taller than Safin has ever reached his world number-one ranking.

 Safin is the older brother of former world No. 1 WTA player, Dinara Safina.

 They are the first and only brother–sister tandem in tennis history who have both achieved No. 1 rankings.

 On court, Safin was famous for his emotional outbursts and sometimes fiery temper.
</item 8>

<item 9>
2010 Pilot Pen Tennis – Men's Doubles
Julian Knowle and Jürgen Melzer were the defending champions, but Melzer chose not to participate this year.As a result, Knowle partnered with Andy Ram, but
they lost to Robert Lindstedt and Horia Tecău in the semifinals.

 Lindstedt and Tecău went on to win the tournament, after defeating Rohan Bopanna and Aisam-ul-Haq Qureshi in the final 6–4, 7–5.
</item 9>

<item 10>
1995 Gerry Weber Open
The 1995 Gerry Weber Open was a men's tennis tournament played on outdoor grass courts.

 It was the 3rd edition of the Gerry Weber Open, and was part of the World Series of the 1995 ATP Tour.

 It took place at the Gerry Weber Stadion in Halle, North Rhine-Westphalia, Germany, from 19 June through 26 June 1995.

 Marc Rosset won the singles title.
</item 10>

<item 11>
2000 Wimbledon Championships – Men's Doubles
Mahesh Bhupathi and Leander Paes were the defending champions, but did not play together in the doubles.

 Bhupathi partnered with David Prinosil and lost in the third round.
</item 11>

<item 12>
Mahesh Bhupathi
Mahesh Shrinivas Bhupathi (born 7 June 1974) is a retired Indian professional tennis player.

 In 1997, he became the first Indian to win a Grand Slam tournament (with Rika Hiraki).

 With his win at the Australian Open mixed doubles in 2006, he joined the elite group of eight tennis players who have achieved a career Grand Slam in mixed
doubles.

 He is also the founder of International Premier Tennis League.

 In December 2016, Bhupathi was appointed as India's next non-playing Davis Cup captain and took over the reins from Anand Amritraj in February 2017.
</item 12>

<item 13>
2005 BNP Paribas Masters – Doubles
Jonas Björkman and Todd Woodbridge were the defending champions, but did not participate together this year.

 Björkman partnered Max Mirnyi, losing in the first round.

 Woodbridge retired from professional tennis earlier in the year.
</item 13>

<item 14>
2004 Canada Masters – Doubles
The 2004 Canada Masters – Doubles was the men's singles event of the one hundred and fifteenth edition of the Canada Masters; a WTA Tier I tournament and the
most prestigious men's tennis tournament held in Canada.

 Mahesh Bhupathi and Max Mirnyi were the defending champions.

 They were both present but did not compete together.

 Mirnyi partnered with Jonas Björkman, but Bhupathi and partner Leander Paes defeated them 6–4, 6–2, in the final.
</item 14>

<item 15>
Rossana de los Ríos
Rossana de los Ríos (born 16 September 1975) is a retired professional tennis player from Paraguay.

 She was born in the Paraguayan capital, Asunción, and now lives in Miami, USA, with her daughter Ana Paula Neffa de los Ríos and her husband Gustavo Neffa, a
retired Paraguayan Association football player who played for Boca Juniors.

 Rossana achieved a career high singles ranking of No. 51 on 12 September 2001, and No. 52 in doubles on the Sony Ericsson WTA Tour.

 De los Ríos played doubles with Grand Slam champions such as Maria Sharapova, Svetlana Kuznetsova, Arantxa Sánchez Vicario, as well as Jelena Janković and
Dinara Safina.

 Rossana is also a former world number one Junior player, having won the 1992 Roland Garros Juniors event.

 De los Ríos participated in six editions (1994, 2001, 2002, 2003, 2009 and 2010) of the Australian Open.
</item 15>

<item 16>
2010 Australian Open – Mixed Doubles
Sania Mirza and Mahesh Bhupathi were the defending champions.

 They accepted the invitation for the tournament, but withdrew before their match against Carly Gullickson and Bernard Tomic and were replaced by Akgul
Amanmuradova and Rik de Voest.
</item 16>

<item 17>
2000 AXA Cup
The 2000 AXA Cup was a men's tennis tournament played on indoor hard courts in London and was part of the International Series Gold of the 2000 ATP Tour.

 It was the 23rd edition of the tournament and ran from February 21 through February 27, 2000.

 Marc Rosset won the singles title.
</item 17>

<item 18>
Jürgen Melzer
Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.

 He reached a career-high singles ranking of world No. 8 in April 2011, and a doubles ranking of world No. 6 in September 2010.

 He is a left-handed tennis player, but is right-handed in everyday life.

 He has a younger brother, Gerald Melzer, with whom he has played doubles in several tournaments.
</item 18>

<item 19>
Max Mirnyi
Maksim "Max" Mirnyi (Belarusian: Максім Мікалаевіч Мірны ] ) (Russian: Максим Николаевич Мирный ] ) (born 6 July 1977, in Minsk) is a Belarusian professional
tennis player.
</item 19>

<item 20>
2011 ATP World Tour Finals
The 2011 ATP World Tour Finals (also known as the 2011 Barclays ATP World Tour Finals for sponsorship reasons) was a tennis tournament that was played at the O
Arena in London, United Kingdom between 20 and 27 November 2011.

 The defending champion in singles was world no. 4 Roger Federer, while the defending champions in doubles were Daniel Nestor and Nenad Zimonjić.

 However, they did not defend their title together as they separated after the 2010 event.

 Zimonjic formed a team with Michaël Llodra for the season, and Nestor partnered with Max Mirnyi.

 Federer successfully defended his crown, winning an unprecedented sixth title, while Nestor and Mirnyi captured the doubles title.
</item 20>
=== END ITEM id=cef641916af15968 ===

=== ITEM id=eb760f0d58586ffc ===
Gold sentences and facts:
Sentence 0: Brainerd Lakes Regional Airport (IATA: BRD, ICAO: KBRD, FAA LID: BRD) is a public use airport located three nautical miles (6 km) northeast of the central business district of Brainerd, a city in Crow Wing County, Minnesota, United States.
  Fact 0.0: Brainerd Lakes Regional Airport has IATA code BRD.
  Fact 0.1: Brainerd Lakes Regional Airport has ICAO code KBRD.
  Fact 0.2: Brainerd Lakes Regional Airport has FAA LID BRD.
  Fact 0.3: Brainerd Lakes Regional Airport is a public use airport.
  Fact 0.4: Brainerd Lakes Regional Airport is located three nautical miles (6 km) northeast of the central business district of Brainerd.
  Fact 0.5: Brainerd is a city in Crow Wing County, Minnesota, United States.
Sentence 1: Salt Lake City International Airport (IATA: SLC, ICAO: KSLC, FAA LID: SLC) is a civil-military airport located about 4 miles west of Downtown Salt Lake City, Utah in the United States.
  Fact 1.0: Salt Lake City International Airport has IATA code SLC.
  Fact 1.1: Salt Lake City International Airport has ICAO code KSLC.
  Fact 1.2: Salt Lake City International Airport has FAA LID SLC.
  Fact 1.3: Salt Lake City International Airport is a civil-military airport.
  Fact 1.4: Salt Lake City International Airport is located about 4 miles west of Downtown Salt Lake City.
  Fact 1.5: Downtown Salt Lake City is in Utah, United States.

Retrieved items:
<item 1>
The material is a compendium of U.S. and international transport, geography, and heritage entries: airports and aviation authorities, rail and transit networks,
ports, highways and bridges, canals and waterways, historic sites, and local districts. Highlights include Jacksonville’s multimodal system and Jaxport; Salt
Lake TRAX and SEPTA; historic Erie Canal infrastructure; bridges over the Red and Colorado rivers; Grand Sky’s UAS park; Groom Lake/Area 51; and notable
</item 1>

<item 2>
Arena (UTA station)
Arena is a light rail station in Downtown Salt Lake City, Utah, in the United States, served by the Blue Line and Green Line of the Utah Transit Authority's
(UTA) TRAX system.

 The Blue Line has service from the Salt Lake Intermodal Hub in Downtown Salt Lake City to Draper.

 The Green Line has service from the Salt Lake City International Airport and to West Valley City via Downtown Salt Lake City.
</item 2>

<item 3>
The entries describe U.S. and Saudi airports and authorities: Atlanta South (formerly Tara Field); remote Yakutat, served through Essential Air Service;
Wilmington, NC; Pennsylvania’s SARAA, overseeing four airports; Ta’if, a regional airport with international flights; Raleigh Exec, a reliever; Texarkana,
serving general aviation and American Eagle; Pensacola, despite its name, without direct international flights; Wilmington, Delaware; Columbus (formerly Port
Columbus); Amarillo, renamed for
</item 3>

<item 4>
City Center (UTA station)
City Center is a light rail station in Downtown Salt Lake City, Utah, in the United States, served by the Blue Line and Green Line of the Utah Transit
Authority's (UTA) TRAX system.

 The Blue Line has service from the Salt Lake Intermodal Hub in Downtown Salt Lake City to Draper.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City).
</item 4>

<item 5>
Grand Forks Municipal Airport
Grand Forks Municipal Airport is a former airport, located within current city limits approximately 3 mi west-northwest of central Grand Forks, North Dakota.

 It was closed shortly after World War II and is now redeveloped as part of the urban area of Grand Forks.
</item 5>

<item 6>
Brainerd Lakes Regional Airport
Brainerd Lakes Regional Airport (IATA: BRD, ICAO: KBRD, FAA LID: BRD) is a public use airport located three nautical miles (6 km) northeast of the central
business district of Brainerd, a city in Crow Wing County, Minnesota, United States.

 The airport is owned by the city and county.

 It is mostly used for general aviation but is also served by one commercial airline.
</item 6>

<item 7>
Brainerd Lakes Regional Airport is a city- and county-owned, general-aviation airport near Brainerd, Minnesota, with one commercial airline. Grand Sky,
established in 2015 at Grand Forks Air Force Base, is a 217-acre UAS business park with runway access. Grand Forks Municipal Airport closed after World War II
and became urban land; Grand Forks International Airport serves the area and offers customs but no scheduled international flights. Nearby Emerado had 414
residents in
</item 7>

<item 8>
Albany International Airport
Albany International Airport (IATA: ALB, ICAO: KALB, FAA LID: ALB) is a public airport seven miles (11 km) northwest of Albany, in Albany County, New York,
United States.

 It is owned by the Albany County Airport Authority.
</item 8>

<item 9>
Temple Square (UTA station)
Temple Square is a light rail station in Downtown Salt Lake City, Utah, in the United States, served by the Blue Line and Green Line of the Utah Transit
Authority's (UTA) TRAX system.

 The Blue Line has service from the Salt Lake Intermodal Hub in Downtown Salt Lake City to Draper.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City).
</item 9>

<item 10>
Salt Lake City Air Route Traffic Control Center
Salt Lake City Air Route Traffic Control Center (ZLC) (radio communications "Salt Lake Center") is one of 22 FAA Area Control Centers in the United States.

 It is located in Salt Lake City, Utah, adjacent to Salt Lake City International Airport.

 It was opened in 1939 and was originally located on the third floor of the old Salt Lake City International Airport terminal.

 The Salt Lake Center (ZLC) covers one of the largest geographical areas of any other control center, totaling approximately 350,000 squares miles.
</item 10>

<item 11>
Jacksonville’s transport network spans road, air, rail, bus and sea. Jaxport runs container terminals at Blount Island, Talleyrand and Dames Point; JTA provides
buses, a people mover and park-and-ride, centered on Rosa Parks Transit Station. Jacksonville International Airport and smaller airports are managed by the
Jacksonville Aviation Authority. Amtrak and intercity buses serve the city; I-95 and I-10 cross it, while I-295 forms a beltway. Salt
</item 11>

<item 12>
Salt Lake City International Airport
Salt Lake City International Airport (IATA: SLC, ICAO: KSLC, FAA LID: SLC) is a civil-military airport located about 4 miles west of Downtown Salt Lake City,
Utah in the United States.

 The airport is the closest commercial airport for more than 2.5 million people and is within a 30-minute drive of nearly 1.3 million jobs.
</item 12>

<item 13>
Grand Forks International Airport
Grand Forks International Airport (IATA: GFK, ICAO: KGFK, FAA LID: GFK) is a public airport five miles (8 km) northwest of Grand Forks, in Grand Forks County,
North Dakota.

 GFK has no scheduled passenger flights out of the country but has an "international" title (like many other airports) because it has customs service for
arrivals from Canada and other countries.
</item 13>

<item 14>
Green Line (TRAX)
The Green Line is a light rail line on the Utah Transit Authority's (UTA) TRAX system in Salt Lake City, Utah, in the United States, operated by the Utah
Transit Authority (UTA).

 It opened on August 7, 2011, and runs between Airport Station at the Salt Lake City International Airport and West Valley Central Station in West Valley City
(via Downtown Salt Lake City) serving a total of eighteen stations: thirteen in Salt Lake City, one in South Salt Lake, and four in West Valley City.
</item 14>

<item 15>
Dane County Regional Airport
Dane County Regional Airport (DCRA) (IATA: MSN, ICAO: KMSN, FAA LID: MSN) (Truax Field) is a civil-military airport located six miles northeast of downtown
Madison, the capital of Wisconsin.

 In the Federal Aviation Administration (FAA) National Plan of Integrated Airport Systems for 2017–2021, it is categorized as a small-hub primary commercial
service facility.
</item 15>

<item 16>
North Temple Bridge/Guadalupe (UTA station)
North Temple Bridge/Guadalupe is a light rail and commuter rail station in Salt Lake City, Utah, United States served by the Green Line of Utah Transit
Authority's (UTA) TRAX light rail system and by the "FrontRunner", UTA's commuter rail train that operates along the Wasatch Front with service from Pleasant
View in northern Weber County through Ogden, Davis County, Salt Lake City, and Salt Lake County to Provo in central Utah County.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City) and connects with the rest of
the TRAX system and UTA's S Line streetcar.

 Although the official name of the station is "North Temple Bridge/Guadalupe", it often referenced by UTA as simply North Temple.
</item 16>

<item 17>
Courthouse (UTA station)
Courthouse is a light rail station in Downtown Salt Lake City, Utah, United States serviced by all three lines of Utah Transit Authority's TRAX light rail
system.

 The Blue Line provides service from Downtown Salt Lake City to Draper.

 The Red Line provides service from the University of Utah to the Daybreak Community of South Jordan.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City).
</item 17>

<item 18>
San Antonio International Airport
San Antonio International Airport (IATA: SAT, ICAO: KSAT, FAA LID: SAT) is an international airport located in San Antonio, Texas and serving the Greater San
Antonio metropolitan area.

 It is located in Uptown Central San Antonio, about 8 miles north of Downtown.

 Its has three runways and covers 2,305 acres (933 ha).

 Its elevation is 809 ft above sea level.

 SAT is a Class C airport.
</item 18>

<item 19>
Grand Sky
Grand Sky is an UAS (unmanned aerial systems)-specific business and aviation park located at Grand Forks Air Force Base near Grand Forks, North Dakota.

 A groundbreaking for the development was held in September 2015, making it the first UAS business and aviation park in the U.S.

 The park consists of 217 acres and includes access to the Grand Forks Air Force Base runway for large UAS flights.
</item 19>

<item 20>
900 South (UTA station)
900 South is a light rail station in Downtown Salt Lake City, Utah, in the United States, served by all three lines of Utah Transit Authority's TRAX light rail
system.

 The Blue Line provides service from Downtown Salt Lake City to Draper.

 The Red Line provides service from the University of Utah to the Daybreak Community of South Jordan.

 The Green Line provides service from the Salt Lake City International Airport to West Valley City (via Downtown Salt Lake City).

 The station opened on 19 September 2005 and is operated by the Utah Transit Authority.

 900 South is notable for being the first infill station constructed along an existing line of the TRAX system.
</item 20>
=== END ITEM id=eb760f0d58586ffc ===

=== ITEM id=9d6a2f318c89ceb0 ===
Gold sentences and facts:
Sentence 0: In most of the world speed limit signs display the limitation within a red circle . This design follows the style set out by the Vienna Convention on Road Signs and Signals , with the exception of United States and Canada . All countries globally worldwide ( except the United Kingdom and United States ) use metric speed limits in kilometres per hour . Metric signs are optional in the United States though less commonly seen , while Samoa uses both units . In Ontario , Canada , the type , location , and frequency of speed limit signs is covered by regulation 615 of the Ontario Highway Traffic Act .
  Fact 0.0: In most of the world, speed limit signs display the limitation within a red circle.
  Fact 0.1: The red-circle speed limit sign design follows the style set out by the Vienna Convention on Road Signs and Signals.
  Fact 0.2: The Vienna Convention style is not followed by the United States and Canada.
  Fact 0.3: All countries worldwide, except the United Kingdom and the United States, use metric speed limits in kilometres per hour.
  Fact 0.4: Metric speed limit signs are optional in the United States.
  Fact 0.5: Metric speed limit signs are less commonly seen in the United States.
  Fact 0.6: Samoa uses both units for speed limits.
  Fact 0.7: In Ontario, Canada, the type, location, and frequency of speed limit signs is covered by regulation 615 of the Ontario Highway Traffic Act.

Retrieved items:
<item 1>
Speed limit
In the European Union , large signposts showing the national ( default ) speed limits of the respective country are usually erected immediately after border
crossings , with a repeater sign some 200 to 500 m ( 660 to 1,640 ft ) after the first sign . Some places provide an additional `` speed zone ahead '' ahead of
the restriction and speed limit reminder signs may appear at regular intervals which may be painted on the road surface . Signs are normally placed on both
sides of the road and in some places there are small ( less than 1 / 4 the size of the sign ) rectangular orange reflector flags attached to both upper right
corners of both signs . The speed limit sign marking the new speed zone may also have the orange flags ; this practice can be observed in New York on highways
where the speed limit varies such as New York State Route 17 . Speed limits on European Motorways in km / h Signage in many countries , especially in Europe ,
conforms to the Vienna Convention on Road Signs and Signals using black text with a red circle on a white background . In the United States , the signs are
usually rectangular with the words `` SPEED LIMIT '' and the values in black on a white background .
</item 1>

<item 2>
Speed limit
German text : `` An insgesamt 1.300 Kilometern der Bundesautobahnen seien inzwischen Streckenbeeinflussungsanlagen zur Harmonisierung des Verkehrsablaufs durch
Geschwindigkeitsbeschränkungen und Gefahrenwarnung installiert worden , teilt die Regierung weiter mit . 2.500 Kilometer Autobahnstrecke könnten mittels
dynamischer Netzbeeinflussungsanlagen gesteuert werden '' Jump up ^ Mark Robinson , P.E. ( January 9 , 2000 ) , Examples of Variable Speed Limit Applications .
Speed Management Workshop ( PDF ) , Transportation Research Board . 79th Annual Meeting , retrieved 2010 - 10 - 17 , `` New Jersey . Status : Active ( installed
in the late 1960s ) . Objective : to provide early warning to motorists of slow traffic or hazardous road conditions . Setting : Urban / Rural - New Jersey
Turnpike . ^ Jump up to : http://ntl.bts.gov/lib/jpodocs/briefing/12164.pdf Jump up ^ `` WYDOT proposes to lower I - 80 speed limit '' .
</item 2>

<item 3>
Speed limit
1992 . Retrieved 2010 - 07 - 10 . fatal accident rates on rural Interstate highways posted at 65 mph or rural non-Interstate highways posted at 55 mph had not
significantly changed after the implementation of the 65 - mph speed limit . Jump up ^ `` South Dakota Speed Monitoring '' ( PDF ) . South Dakota Department of
Transportation . 2012 . Retrieved 2014 - 12 - 19 . Jump up ^ `` Written Answers to Questions : Road Accidents '' . Hansard . House of Commons . 2003 - 01 - 31 .
Retrieved 2010 - 04 - 23 . TRL research on urban speed management methods published in 1998 ( TRL Report 363 ) found only an average 1 mph drop in speeds and no
discernible accident reduction in accidents in 20 mph limits using only signs . Advisory speed limits are not normally approved in England and Wales . However ,
the more successful 20 mph zones that use self enforcing traffic calming features achieved average speed reductions of around 10 mph which produced a 70 per
cent .
</item 3>

<item 4>
Speed limit
Jump up ^ MUTCD Sections 2B. 13 - 16 # 12 Jump up ^ `` California Vehicle Code § 21400 ( b ) '' . The State of California . January 1 , 2012 . Retrieved 2013 -
07 - 28 . Jump up ^ Transportation Research Board of the National Academies ; Kay Fitzpatrick ; Paul Carlson ; Marcus A. Brewer ; Mark D. Wooldridge ; Shaw -
Pin Miaou ; Texas Transportation Institute ( October 6 , 2003 ) . NCHRP Report 504 -- Design Speed , Operating Speed , and Posted Speed Practices ( PDF ) .
onlinepubs.trb.org . Washington , D.C. : National Academies Press . p. 88 . ISBN 0 - 309 - 08767 - 8 . ISSN 0077 - 5614 . Archived from the original on April 12
, 2014 . Retrieved 2009 - 09 - 16 .
</item 4>

<item 5>
Speed limit
The U.S. Federal Highway Administration 's Manual on Uniform Traffic Control Devices provides guidelines for the appearance of speed limit signs . In Alaska and
California , speed limits are often labeled `` MAXIMUM SPEED '' instead . In Oregon , most speed limit signs just say `` SPEED '' and the number . Canada has
similar signs bearing the legend `` MAXIMUM '' and in km / h instead of mph . `` Maximum '' is used instead of `` Speed Limit '' because it has similar meanings
in English and French . Australian signs are rectangular but have a red circle like the Vienna Convention signs . The speed limit is commonly set at or below
the 85th percentile operating speed ( being the speed which no more than 15 % of traffic is exceeding ) and in the US is frequently set 4 to 8 mph ( 6 to 13 km
/ h ) below that speed . Thus , if the 85th percentile operating speed as measured by a Traffic and Engineering Survey exceeds the design speed , legal
protection is given to motorists traveling at such speeds ( design speed is `` based on conservative assumptions about driver , vehicle and roadway
characteristics '' ) .
</item 5>

<item 6>
Speed limit
The speeding fatality rate for local roads is three times that for Interstates Jump up ^ http://www.pe.com/articles/speed-776756-survey-limit.html Jump up ^
http://caselaw.findlaw.com/mt-supreme-court/1110919.html Jump up ^
http://vincenzeslaw.com/4-ways-virginia-reckless-driving-charges-handled-differently-fairfax-county-arlington-alexandria-stafford/ Jump up ^ `` Traffic
Operations : Road Signs '' . Government of South Australia . 2002 - 08 - 23 ( last update date ) . Retrieved 2010 - 09 - 26 . Most regulatory signs are
rectangular with a black legend on a white background ... ( exceptions include ) speed restriction signs ( symbol enclosed in a red circle ) '' Check date
values in : date = ( help ) Jump up ^ `` Speed Zoning Information '' ( PDF ) . Institute of Transportation Engineers . 22 March 2004 . Retrieved 2009 - 09 - 17
. Jump up ^ MUTCD Sections 2B.
</item 6>

<item 7>
Speed limit
The theory behind the 85th percentile rules is , that as a policy , most citizens should be deemed reasonable and prudent , and limits must be practical to
enforce . However , there are some circumstances where motorists do not tend to process all the risks involved , and as a mass choose a poor 85th percentile
speed . This rule in substance is a process for voting the speed limit by driving ; and in contrast to delegating the speed limit to an engineering expert . The
maximum speed permitted by statute , as posted , is normally based on ideal driving conditions , and the basic speed rule always applies . Violation of the
statute generally raises a rebuttable presumption of negligence . In international European roads , speed should be taken into account at design stage .
</item 7>

<item 8>
Speed limit
Variable speed limits ( edit ) Example variable speed limit sign in the United States Digital speed limit sign for variable speed limits In 1965 , the first
known experiments with variable speed limit signs took place on a 30 km stretch of German motorway A8 between Munich and the border city of Salzburg , Austria .
Mechanically variable message signs could display speeds of 60 , 80 and 100 km / h , `` danger zone '' or `` accident '' . Personnel monitored traffic using
video technology , and manually controlled the signage . Beginning in the 1970s , additional advanced traffic control systems were put into service . Modern
motorway control systems can work without human intervention using various types of sensors to measure traffic flow and weather conditions . In 2009 , 1,300 km
( 810 mi ) of German motorways were equipped with such systems . In the late 1960s , heavily traveled portions of the New Jersey Turnpike began using variable
speed limit signs , in combination with variable message signs . Officials can adjust the speed limit according to weather , traffic conditions , and
construction .
</item 8>

<item 9>
Speed limit
Speed limit - wikipedia Speed limit Jump to : navigation , search This article is about road speed limits . For speed of light , see special relativity . For
road speed limits in specific countries , see Speed limits by country . For rail speed limits , see Slow zone . A typical 60 km / h speed limit sign used in
Australia A typical 50 mph speed limit sign in the United States A typical 50 mph speed limit sign in the United Kingdom and 50 km / h speed limit sign in Hong
Kong Road speed limits are used in most countries to set the maximum ( or minimum in some cases ) speed at which road vehicles may legally travel on particular
stretches of road . Speed limits may be variable and in some places speed is unlimited ( e.g. on some Autobahn sections in Germany ) . Speed limits are normally
indicated on a traffic sign . Speed limits are commonly set by the legislative bodies of nations or provincial governments and enforced by national or regional
police or judicial bodies . The first maximum speed limit was the 10 mph ( 16 km / h ) limit introduced in the United Kingdom in 1861 .
</item 9>

<item 10>
Speed limit
p. 343 . External links ( edit ) Wikimedia Commons has media related to Speed limit signs and Driver speed and relative risk of an accident . Global map of
speed limits from Wikispeedia A Walk Through The History of Speed Limit Signs in The US John F. Carr 's State Traffic and Speed Laws Global map of speed limits
from OpenStreetMap Traffic signs Signs Warning sign Regulatory sign Prohibitory traffic sign Mandatory sign Special regulation sign Stop sign Yield sign
Crossbuck Dead End sign One - way traffic Speed limit ( by country ) Advisory speed limit Information sign Direction , position , or indication sign Variable -
message sign Bilingual sign Driver location signs Logo sign Priority to the right By comparison Comparison of European road signs Comparison of MUTCD -
influenced traffic signs Comparison of traffic signs in English - speaking countries By country Africa Botswana Mauritius South Africa Zimbabwe Asia Azerbaijan
Bangladesh Brunei Cambodia China Hong Kong India Indonesia Iran Israel Japan Laos Malaysia Nepal Pakistan Singapore South Korea Sri Lanka Thailand Turkey United
Arab Emirates Vietnam Europe Austria Bosnia and Herzegovina Czech Republic Denmark Estonia Finland France Germany Greece Iceland Ireland Italy Liechtenstein
Netherlands Norway Poland Sweden Switzerland Ukraine United Kingdom Scotland Wales North America Canada Mexico United States Oceania Australia New Zealand South
America Argentina Brazil Chile Colombia Lights Traffic
</item 10>

<item 11>
Speed limit
But `` → '' and `` ここ から '' is `` from here '' . Philippines Philippines End speed limit 35 mph United States End speed limit ( custom ) United States ( archaic
) Advisory speed limit ( edit ) Further information : Advisory speed limit Advisory speed limits may provide a safe suggested speed in an area , or warn of the
safe maximum speed for dangerous curves . See also ( edit ) Advisory speed limit Assured Clear Distance Ahead ( ACDA ) Design speed Functional classification
Negligence per se Operating speed Radar speed sign Solomon curve Speed limits by country Stopping sight distance Traffic violations reciprocity Traffic
psychology Notes ( edit ) Jump up ^ World Health Organisation ( 2004 ) p. foreword , `` In high - income countries , an established set of interventions have
contributed to significant reductions in the incidence and impact of road traffic injuries . These include the enforcement of legislation to control speed and
alcohol consumption , mandating the use of seat - belts and crash helmets , and the safer design and use of roads and vehicles . '' ^ Jump up to : Table 3 , J.
Stuster and Z .
</item 11>

<item 12>
Speed limit
Bundesanstalt für Straßenwesen ( Federal Highway Research Institute ) . Bundesanstalt für Straßenwesen . Retrieved 2013 - 09 - 10 . Check date values in : year
= / date = mismatch ( help ) Jump up ^ Liu , Cejun ; Chen , Chou - Lin ( 2009 ) . `` An Analysis of Speeding - Related Crashes : Definitions and the Effects of
Road Environments '' ( PDF ) . National Highway Traffic Safety Administration . Jump up ^ http://www.thenewspaper.com/news/38/3801.asp Jump up ^
http://www.nbcdfw.com/investigations/Dallas-Freeways-Where-Almost-Everyone-Speeds-138851784.html Jump up ^ `` Design Speed , Operating Speed , and Posted Speed
Practices ( Report 504 ) '' ( PDF ) . National Cooperative Highway Research Program . Jump up ^ `` Design Speed , Operating Speed , and Posted Speed Practices (
Report 504 ) '' ( PDF ) . National Cooperative Highway Research Program . A significant concern with the 1954 design speed concept was the language of the
definition and its relationship with operational speed measures .
</item 12>

<item 13>
Speed limit
Per distance traveled , consequences of inappropriate speed are more frequent on lower speed , lower quality roads ; in the United States , for example , the ``
speeding fatality rate for local roads is three times that for Interstates '' Citations for violations of the basic speed law without a crash have sometimes
been ruled unfairly vague or arbitrary , hence a violation the due process of law , at least in the State of Montana . Even within states , differing
jurisdictions ( counties and cities ) choose to prosecute similar cases with differing approaches . Maximum speed limits ( edit ) A speed limit sign in Ontario
In France city sign has value of speed limit A street limited at 30 km / h End of speed limit , previous speed limit applies Most public roads in most countries
have a legally assigned numerical maximum speed limit which applies on all roads unless otherwise stated ; lower speed limits are often shown on a sign at the
start of the restricted section , although the presence of streetlights or the physical arrangement of the road may sometimes also be used instead . A posted
speed limit may only apply to that road or to all roads beyond the sign that defines them depending on local laws .
</item 13>

<item 14>
Speed limit
Jump up ^ `` About limits - Speed limits '' . The official New Zealand Road Code . New Zealand Transport Agency . Retrieved 8 August 2012 . Open road speed
limits - The signs below mean that the maximum speed that you can travel at is 100 km / h . Jump up ^ Rule 21
http://www.legislation.sa.gov.au/lz/c/r/australian%20road%20rules/current/1999.219.un.pdf Further reading ( edit ) Actual Speeds on the Roads Compared to the
Posted Limits , Final Report 551 , Arizona Dept of Transportation , October 2004 . Effects of Raising and Lowering Speed Limits on Selected Roadway Sections ,
United States Publication No . FHWA - RD - 97 - 084 , January 1997 . Effect of 20 mph traffic speed zones on road injuries in London , 1986 - 2006 : controlled
interrupted time series analysis British Medical Journal 2009 .
</item 14>

<item 15>
Speed limit
The 2009 technical report An Analysis of Speeding - Related Crashes : Definitions and the Effects of Road Environments by the National Highway Traffic Safety
Administration showed that about 55 percent of all speeding - related crashes in fatal crashes had `` exceeding posted speed limits '' among their crash factors
, and 45 percent had `` driving too fast for conditions '' among their crash factors . However , the authors of the report did not attempt to determine whether
the factors were actually a crash cause , contributor , or an unrelated factor . Furthermore , separate research finds that only 1.6 % of crashes are `` caused
'' by drivers that exceed the posted speed limit . Finally , exceeding the posted limit may not be a remarkable factor in crash analysis as there exist roadways
where virtually all motorists are in technical violation of the law .
</item 15>

<item 16>
Speed limit
In international European roads , speed should be taken into account at design stage . Maximum speed recommended by international European road design standard
Road classification 60 km / h 80 km / h ( 50 mph ) 100 km / h ( 60 mph ) 120 km / h ( 75 mph ) 140 km / h ( 85 mph ) Motorway x 80 100 120 140 Express road 60
80 100 120 x Road 60 80 100 x x Minimum speed limits ( edit ) UK minimum speed limit sign Some roads also have `` minimum speed limits '' , where slow speeds
can impede traffic flow or be dangerous . Signs often use blue circles based on the obligatory signs of the Vienna Convention on Road Signs and Signals . A
Japanese minimum speed sign has the same design as a maximum speed sign , but with a horizontal line below the number . In the United States of America , they
are also identical to their respective maximum speed limit signs with the exception of the text `` MINIMUM SPEED '' . This minimum speed is not so common , as
the risk usually raise with higher speed and not with lower speed .
</item 16>

<item 17>
Speed limit
; for example California Vehicle Code section 22350 which states that `` No person shall drive a vehicle upon a highway at a speed greater than is reasonable
... and in no event at a speed which endangers the safety of persons or property '' . The basic speed law is almost always supplemented by specific maximum or
minimum limits , but applies regardless . The reasonable speed may be different than the posted speed limit in conditions such as fog , heavy rain , ice , snow
, gravel , sharp corners , blinding glare , darkness , crossing traffic , or when there is an obstructed view of orthogonal traffic -- such as by road curvature
, parked cars , vegetation , or snow banks -- thus limiting the Assured Clear Distance Ahead ( ACDA ) . Basic speed laws are statutized reinforcements of the
centuries - old common law negligence doctrine as specifically applied to vehicular speed .
</item 17>

<item 18>
Speed limit
Retrieved 2009 - 09 - 16 . ^ Jump up to : http://tti.tamu.edu/documents/1465-1.pdf Jump up ^
http://azdot.gov/business/engineering-and-construction/traffic/faq/establishing-speed-limits Jump up ^
http://www.ksdot.org/bureaus/burTrafficSaf/brochures/establishingspeedlimits.asp Jump up ^ Public opposition to speed limits being set by an authority , often
arise because such agency has been viewed as abusing its power -- such as by arbitrary indiscretion or by creating `` speed traps . '' Because an expert can
theoretically calculate a safer speed limit , than the populace 's vote by driving , it is beneficial that local governments preserve strong public trust with
their integrity in speed regulation . See A Policy on Geometric Design of Highways and Streets , AASHTO , 4th Ed. , 2001 ; ISBN 1 - 56051 - 156 - 7 Jump up ^
USLIMITS2 : A Tool to Aid Practitioners in Determining Appropriate Speed Limit Recommendations Jump up ^ `` Riggs v. Gasser Motors , 22 Cal . App .
</item 18>

<item 19>
Speed limit
North America Canada Mexico United States Oceania Australia New Zealand South America Argentina Brazil Chile Colombia Lights Traffic light Traffic - light
signalling and operation Traffic light control and coordination Typefaces Alfabeto Normale ( IT ) Austria ( AT ) Caractères ( FR ) Clarendon ( US ) Clearview (
US / CA / ID / PH / LK ) DIN 1451 ( DE / SADC ) Drogowskaz ( PL ) Enigmatic ( JP / KR ) Highway Gothic ( Global ) Bitstream Vera Sans ( TW ) Frutiger ( Europe )
GOST 10807 - 78 ( USSR ) GOST R 52290 - 2004 ( RU ) Hangil ( KR ) LLM Lettering ( MY ) Motorway ( Europe ) NPS Rawlinson Roadway ( US ) Panno ( KR ) SNV ( CH )
Tern ( Europe ) Trafikkalfabetet ( NO ) Transport ( UK ) Tratex ( SE ) Vialog ( JP ) Conventions Geneva Convention on Road Traffic Vienna Convention on Road
Traffic Vienna Convention on Road Signs and Signals Manual on Uniform Traffic Control Devices ( US ) SADC Road Traffic Signs Manual ( SADC ) Traffic Signs
Regulations and General Directions ( UK )
</item 19>

<item 20>
Speed limit
Historically , the Pedestrians ' Association and the Automobile Association were described as `` bitterly opposed '' in the early years of United Kingdom
motoring legislation . More recently organisations such as RoadPeace , Twenty is Plenty , and Vision Zero have campaigned for lower speed limits in residential
areas . Signage ( edit ) In most of the world speed limit signs display the limitation within a red circle . This design follows the style set out by the Vienna
Convention on Road Signs and Signals , with the exception of United States and Canada . All countries globally worldwide ( except the United Kingdom and United
States ) use metric speed limits in kilometres per hour . Metric signs are optional in the United States though less commonly seen , while Samoa uses both units
. In Ontario , Canada , the type , location , and frequency of speed limit signs is covered by regulation 615 of the Ontario Highway Traffic Act .
</item 20>
=== END ITEM id=9d6a2f318c89ceb0 ===

=== ITEM id=1501858a00146a0d ===
Gold sentences and facts:
Sentence 0: Within eukaryotic cells , DNA is organized into long structures called chromosomes . During cell division these chromosomes are duplicated in the process of DNA replication , providing each cell its own complete set of chromosomes . Eukaryotic organisms ( animals , plants , fungi and protists ) store most of their DNA inside the cell nucleus and some of their DNA in organelles , such as mitochondria or chloroplasts . In contrast prokaryotes ( bacteria and archaea ) store their DNA only in the cytoplasm . Within the eukaryotic chromosomes , chromatin proteins such as histones compact and organize DNA . These compact structures guide the interactions between DNA and other proteins , helping control which parts of the DNA are transcribed .
  Fact 0.0: Within eukaryotic cells, DNA is organized into long structures called chromosomes.
  Fact 0.1: During cell division, chromosomes are duplicated in the process of DNA replication.
  Fact 0.2: DNA replication during cell division provides each cell its own complete set of chromosomes.
  Fact 0.3: Eukaryotic organisms (animals, plants, fungi and protists) store most of their DNA inside the cell nucleus.
  Fact 0.4: Eukaryotic organisms store some of their DNA in organelles, such as mitochondria or chloroplasts.
  Fact 0.5: Prokaryotes (bacteria and archaea) store their DNA only in the cytoplasm, in contrast to eukaryotes.
  Fact 0.6: Within eukaryotic chromosomes, chromatin proteins such as histones compact and organize DNA.
  Fact 0.7: The compact structures formed by chromatin proteins guide the interactions between DNA and other proteins.
  Fact 0.8: The compact structures formed by chromatin proteins help control which parts of the DNA are transcribed.
Sentence 1: Genomic DNA is tightly and orderly packed in the process called DNA condensation , to fit the small available volumes of the cell . In eukaryotes , DNA is located in the cell nucleus , with small amounts in mitochondria and chloroplasts . In prokaryotes , the DNA is held within an irregularly shaped body in the cytoplasm called the nucleoid . The genetic information in a genome is held within genes , and the complete set of this information in an organism is called its genotype . A gene is a unit of heredity and is a region of DNA that influences a particular characteristic in an organism . Genes contain an open reading frame that can be transcribed , and regulatory sequences such as promoters and enhancers , which control transcription of the open reading frame .
  Fact 1.0: Genomic DNA is tightly and orderly packed in a process called DNA condensation.
  Fact 1.1: DNA condensation fits genomic DNA into the small available volumes of the cell.
  Fact 1.2: In eukaryotes, DNA is located in the cell nucleus, with small amounts in mitochondria and chloroplasts.
  Fact 1.3: In prokaryotes, DNA is held within an irregularly shaped body in the cytoplasm called the nucleoid.
  Fact 1.4: The genetic information in a genome is held within genes.
  Fact 1.5: The complete set of genetic information in an organism is called its genotype.
  Fact 1.6: A gene is a unit of heredity.
  Fact 1.7: A gene is a region of DNA that influences a particular characteristic in an organism.
  Fact 1.8: Genes contain an open reading frame that can be transcribed.
  Fact 1.9: Genes contain regulatory sequences such as promoters and enhancers.
  Fact 1.10: The regulatory sequences such as promoters and enhancers control transcription of the open reading frame.
Sentence 2: DNA usually occurs as linear chromosomes in eukaryotes , and circular chromosomes in prokaryotes . The set of chromosomes in a cell makes up its genome ; the human genome has approximately 3 billion base pairs of DNA arranged into 46 chromosomes . The information carried by DNA is held in the sequence of pieces of DNA called genes . Transmission of genetic information in genes is achieved via complementary base pairing . For example , in transcription , when a cell uses the information in a gene , the DNA sequence is copied into a complementary RNA sequence through the attraction between the DNA and the correct RNA nucleotides . Usually , this RNA copy is then used to make a matching protein sequence in a process called translation , which depends on the same interaction between RNA nucleotides . In alternative fashion , a cell may simply copy its genetic information in a process called DNA replication . The details of these functions are covered in other articles ; here the focus is on the interactions between DNA and other molecules that mediate the function of the genome .
  Fact 2.0: DNA usually occurs as linear chromosomes in eukaryotes.
  Fact 2.1: DNA usually occurs as circular chromosomes in prokaryotes.
  Fact 2.2: The set of chromosomes in a cell makes up its genome.
  Fact 2.3: The human genome has approximately 3 billion base pairs of DNA.
  Fact 2.4: The human genome's DNA is arranged into 46 chromosomes.
  Fact 2.5: The information carried by DNA is held in the sequence of pieces of DNA called genes.
  Fact 2.6: Transmission of genetic information in genes is achieved via complementary base pairing.
  Fact 2.7: In transcription, when a cell uses the information in a gene, the DNA sequence is copied into a complementary RNA sequence.
  Fact 2.8: The copying in transcription happens through attraction between the DNA and the correct RNA nucleotides.
  Fact 2.9: The RNA copy is usually then used to make a matching protein sequence in a process called translation.
  Fact 2.10: Translation depends on the same interaction between RNA nucleotides.
  Fact 2.11: In an alternative fashion, a cell may simply copy its genetic information in a process called DNA replication.
  Fact 2.12: The details of these functions are covered in other articles.
  Fact 2.13: The focus of this text is on the interactions between DNA and other molecules that mediate the function of the genome.

Retrieved items:
<item 1>
DNA
In this way , the base on the old strand dictates which base appears on the new strand , and the cell ends up with a perfect copy of its DNA . Extracellular
nucleic acids Naked extracellular DNA ( eDNA ) , most of it released by cell death , is nearly ubiquitous in the environment . Its concentration in soil may be
as high as 2 μg / L , and its concentration in natural aquatic environments may be as high at 88 μg / L. Various possible functions have been proposed for eDNA
: it may be involved in horizontal gene transfer ; it may provide nutrients ; and it may act as a buffer to recruit or titrate ions or antibiotics .
Extracellular DNA acts as a functional extracellular matrix component in the biofilms of several bacterial species . It may act as a recognition factor to
regulate the attachment and dispersal of specific cell types in the biofilm ; it may contribute to biofilm formation ; and it may contribute to the biofilm 's
physical strength and resistance to biological stress . Cell - free fetal DNA is found in the blood of the mother , and can be sequenced to determine a great
deal of information about the developing fetus .
</item 1>

<item 2>
DNA
Image from Strong , 2004 . Further information : DNA nanotechnology DNA nanotechnology uses the unique molecular recognition properties of DNA and other nucleic
acids to create self - assembling branched DNA complexes with useful properties . DNA is thus used as a structural material rather than as a carrier of
biological information . This has led to the creation of two - dimensional periodic lattices ( both tile - based and using the DNA origami method ) and three -
dimensional structures in the shapes of polyhedra . Nanomechanical devices and algorithmic self - assembly have also been demonstrated , and these DNA
structures have been used to template the arrangement of other molecules such as gold nanoparticles and streptavidin proteins . History and anthropology Further
information : Phylogenetics and Genetic genealogy Because DNA collects mutations over time , which are then inherited , it contains historical information , and
, by comparing DNA sequences , geneticists can infer the evolutionary history of organisms , their phylogeny . This field of phylogenetics is a powerful tool in
evolutionary biology . If DNA sequences within a species are compared , population geneticists can learn the history of particular populations .
</item 2>

<item 3>
DNA
Claims for older DNA have been made , most notably a report of the isolation of a viable bacterium from a salt crystal 250 million years old , but these claims
are controversial . Building blocks of DNA ( adenine , guanine , and related organic molecules ) may have been formed extraterrestrially in outer space .
Complex DNA and RNA organic compounds of life , including uracil , cytosine , and thymine , have also been formed in the laboratory under conditions mimicking
those found in outer space , using starting chemicals , such as pyrimidine , found in meteorites . Pyrimidine , like polycyclic aromatic hydrocarbons ( PAHs ) ,
the most carbon - rich chemical found in the universe , may have been formed in red giants or in interstellar cosmic dust and gas clouds . Uses in technology
Genetic engineering Further information : Molecular biology , Nucleic acid methods , and Genetic engineering Methods have been developed to purify DNA from
organisms , such as phenol - chloroform extraction , and to manipulate it in the laboratory , such as restriction digests and the polymerase chain reaction .
Modern biology and biochemistry make intensive use of these techniques in recombinant DNA technology .
</item 3>

<item 4>
DNA
The DNA sequence may be aligned with other DNA sequences to identify homologous sequences and locate the specific mutations that make them distinct . These
techniques , especially multiple sequence alignment , are used in studying phylogenetic relationships and protein function . Data sets representing entire
genomes ' worth of DNA sequences , such as those produced by the Human Genome Project , are difficult to use without the annotations that identify the locations
of genes and regulatory elements on each chromosome . Regions of DNA sequence that have the characteristic patterns associated with protein - or RNA - coding
genes can be identified by gene finding algorithms , which allow researchers to predict the presence of particular gene products and their possible functions in
an organism even before they have been isolated experimentally . Entire genomes may also be compared , which can shed light on the evolutionary history of
particular organism and permit the examination of complex evolutionary events . DNA nanotechnology The DNA structure at left ( schematic shown ) will self -
assemble into the structure visualized by atomic force microscopy at right . DNA nanotechnology is the field that seeks to design nanoscale structures using the
molecular recognition properties of DNA molecules . Image from Strong , 2004 .
</item 4>

<item 5>
Recombinant DNA combines sequences from different sources and can be introduced into organisms using plasmids or viral vectors to produce proteins, support
research, or improve agriculture. DNA profiling compares variable repetitive DNA regions to identify people from biological evidence; developed by Alec Jeffreys
in 1984, it is used in forensics, victim identification, and paternity testing. Mixed or contaminated samples complicate interpretation, requiring strict
handling. DNA tests can estimate parentage with high probability, including during pregnancy
</item 5>

<item 6>
The excerpt lists sources on DNA, including a PBS transcript and an article about DNA and the Cohanim tradition. Most references concern DNA as digital data
storage: a 2013 *Nature* paper on practical, high-capacity storage in synthesized DNA, related *Wall Street Journal* coverage and commentary, a 2016
presentation on programmable bacterial membranes, and a German patent for molecular DNA storage. It also cites Friedrich Miescher’s 1871 work.
</item 6>

<item 7>
DNA’s hereditary role was established through key discoveries: Astbury’s 1937 X-ray patterns revealed its regular structure; Avery, MacLeod, and McCarty
identified it as the transforming principle in 1943; and Hershey and Chase confirmed it as genetic material in 1952. Watson and Crick proposed the accepted
double-helix model in 1953. DNA occurs in related forms: common, hydrated B-DNA; wider, right-handed A-DNA, found in dehydr
</item 7>

<item 8>
The material surveys DNA damage, mutation, aging, and cancer; mutagens, repair, replication, telomeres, and epigenetic modifications; and unusual DNA bases
found in organisms and phages. It also covers DNA structure and gene regulation, genome evolution, and extracellular DNA’s roles in bacterial biofilms and
antibiotic resistance. Other topics include disputed claims about arsenic-based life and ancient DNA, DNA storage and nanotechnology, and the possible formation
of DNA building blocks in space.
</item 8>

<item 9>
The excerpt is a reference list covering DNA structure and supercoiling, cell and bacterial genetics, the human genome sequence, DNAzymes and intracellular
sensing, bioinformatics and sequence-analysis methods, phylogenomic inference, and DNA nanotechnology. It cites textbooks and studies published from 1984 to
2015, including work in *Nature*, *Science*, and PNAS.
</item 9>

<item 10>
DNA
( Audio help ) More spoken articles DNA at Curlie ( based on DMOZ ) DNA binding site prediction on protein DNA the Double Helix Game From the official Nobel
Prize web site DNA under electron microscope Dolan DNA Learning Center Double Helix : 50 years of DNA , Nature Proteopedia DNA Proteopedia Forms_of_DNA ENCODE
threads explorer ENCODE home page . Nature Double Helix 1953 -- 2003 National Centre for Biotechnology Education Genetic Education Modules for Teachers -- DNA
from the Beginning Study Guide PDB Molecule of the Month DNA Clue to chemistry of heredity found The New York Times June 1953 . First American newspaper
coverage of the discovery of the DNA structure Olby R ( January 2003 ) . `` Quiet debut for the double helix '' . Nature . 421 ( 6921 ) : 402 -- 5 . Bibcode :
2003Natur. 421 ... 402O . doi : 10.1038 / nature01397 . PMID 12540907 . DNA from the Beginning Another DNA Learning Center site on DNA , genes , and heredity
from Mendel to the human genome project .
</item 10>

<item 11>
The cited works cover DNA’s structural and biological roles: mammalian telomeres form large duplex loops; DNA can control matter at the nanoscale and
self-assemble into a box with a controllable lid. Other topics include epigenetic regulation of human embryonic stem cells, prenatal analysis of the fetal
genome, and the diversity and organizing functions of prokaryotic chromosomal and nucleoid-associated proteins.
</item 11>

<item 12>
DNA
This can be used in studies ranging from ecological genetics to anthropology ; For example , DNA evidence is being used to try to identify the Ten Lost Tribes
of Israel . Information storage Main article : DNA digital data storage In a paper published in Nature in January 2013 , scientists from the European
Bioinformatics Institute and Agilent Technologies proposed a mechanism to use DNA 's ability to code information as a means of digital data storage . The group
was able to encode 739 kilobytes of data into DNA code , synthesize the actual DNA , then sequence the DNA and decode the information back to its original form
, with a reported 100 % accuracy . The encoded information consisted of text files and audio files . A prior experiment was published in August 2012 . It was
conducted by researchers at Harvard University , where the text of a 54,000 - word book was encoded in DNA . Moreover , in living cells , the storage can be
turned active by enzymes . Light - gated protein domains fused to DNA processing enzymes are suitable for that task in vitro . Fluorescent exonucleases can
transmit the output according to the nucleotide they have read .
</item 12>

<item 13>
DNA
Modern biology and biochemistry make intensive use of these techniques in recombinant DNA technology . Recombinant DNA is a man - made DNA sequence that has
been assembled from other DNA sequences . They can be transformed into organisms in the form of plasmids or in the appropriate format , by using a viral vector
. The genetically modified organisms produced can be used to produce products such as recombinant proteins , used in medical research , or be grown in
agriculture . DNA profiling Further information : DNA profiling Forensic scientists can use DNA in blood , semen , skin , saliva or hair found at a crime scene
to identify a matching DNA of an individual , such as a perpetrator . This process is formally termed DNA profiling , but may also be called `` genetic
fingerprinting '' . In DNA profiling , the lengths of variable sections of repetitive DNA , such as short tandem repeats and minisatellites , are compared
between people . This method is usually an extremely reliable technique for identifying a matching DNA . However , identification can be complicated if the
scene is contaminated with DNA from several people .
</item 13>

<item 14>
DNA
Transcript available from PBS.org Archived 28 June 2017 at the Wayback Machine ... Retrieved 4 March 2006 . Jump up ^ Kleiman , Yaakov . `` The Cohanim / DNA
Connection : The fascinating story of how DNA studies confirm an ancient biblical tradition '' . Archived 25 April 2016 at the Wayback Machine . aish.com ( 13
January 2000 ) . Retrieved 4 March 2006 . Jump up ^ Goldman N , Bertone P , Chen S , Dessimoz C , LeProust EM , Sipos B , Birney E ( February 2013 ) . ``
Towards practical , high - capacity , low - maintenance information storage in synthesized DNA '' . Nature . 494 ( 7435 ) : 77 -- 80 . Bibcode : 2013Natur. 494
... 77G . doi : 10.1038 / nature11875 . PMC 3672958 . PMID 23354052 . Jump up ^ Naik , Gautam ( 24 January 2013 ) . `` Storing Digital Data in DNA '' .
</item 14>

<item 15>
DNA
However , identification can be complicated if the scene is contaminated with DNA from several people . DNA profiling was developed in 1984 by British
geneticist Sir Alec Jeffreys , and first used in forensic science to convict Colin Pitchfork in the 1988 Enderby murders case . The development of forensic
science and the ability to now obtain genetic matching on minute samples of blood , skin , saliva , or hair has led to re-examining many cases . Evidence can
now be uncovered that was scientifically impossible at the time of the original examination . Combined with the removal of the double jeopardy law in some
places , this can allow cases to be reopened where prior trials have failed to produce sufficient evidence to convince a jury . People charged with serious
crimes may be required to provide a sample of DNA for matching purposes . The most obvious defense to DNA matches obtained forensically is to claim that
cross-contamination of evidence has occurred . This has resulted in meticulous strict handling procedures with new cases of serious crime . DNA profiling is
also used successfully to positively identify victims of mass casualty incidents , bodies or body parts in serious accidents , and individual victims in mass
war graves , via matching to family members .
</item 15>

<item 16>
DNA
Genes and genomes Further information : Cell nucleus , Chromatin , Chromosome , Gene , and Noncoding DNA Genomic DNA is tightly and orderly packed in the
process called DNA condensation , to fit the small available volumes of the cell . In eukaryotes , DNA is located in the cell nucleus , with small amounts in
mitochondria and chloroplasts . In prokaryotes , the DNA is held within an irregularly shaped body in the cytoplasm called the nucleoid . The genetic
information in a genome is held within genes , and the complete set of this information in an organism is called its genotype . A gene is a unit of heredity and
is a region of DNA that influences a particular characteristic in an organism . Genes contain an open reading frame that can be transcribed , and regulatory
sequences such as promoters and enhancers , which control transcription of the open reading frame . In many species , only a small fraction of the total
sequence of the genome encodes protein . For example , only about 1.5 % of the human genome consists of protein - coding exons , with over 50 % of human DNA
consisting of non-coding repetitive sequences .
</item 16>

<item 17>
DNA
Biological functions Location of eukaryote nuclear DNA within the chromosomes . DNA usually occurs as linear chromosomes in eukaryotes , and circular
chromosomes in prokaryotes . The set of chromosomes in a cell makes up its genome ; the human genome has approximately 3 billion base pairs of DNA arranged into
46 chromosomes . The information carried by DNA is held in the sequence of pieces of DNA called genes . Transmission of genetic information in genes is achieved
via complementary base pairing . For example , in transcription , when a cell uses the information in a gene , the DNA sequence is copied into a complementary
RNA sequence through the attraction between the DNA and the correct RNA nucleotides . Usually , this RNA copy is then used to make a matching protein sequence
in a process called translation , which depends on the same interaction between RNA nucleotides . In alternative fashion , a cell may simply copy its genetic
information in a process called DNA replication . The details of these functions are covered in other articles ; here the focus is on the interactions between
DNA and other molecules that mediate the function of the genome .
</item 17>

<item 18>
DNA
DNA profiling is also used in DNA paternity testing to determine if someone is the biological parent or grandparent of a child with the probability of parentage
is typically 99.99 % when the alleged parent is biologically related to the child . Normal DNA sequencing methods happen after birth , but there are new methods
to test paternity while a mother is still pregnant . DNA enzymes or catalytic DNA Further information : Deoxyribozyme Deoxyribozymes , also called DNAzymes or
catalytic DNA , are first discovered in 1994 . They are mostly single stranded DNA sequences isolated from a large pool of random DNA sequences through a
combinatorial approach called in vitro selection or systematic evolution of ligands by exponential enrichment ( SELEX ) . DNAzymes catalyze variety of chemical
reactions including RNA - DNA cleavage , RNA - DNA ligation , amino acids phosphorylation - dephosphorylation , carbon - carbon bond formation , and etc .
DNAzymes can enhance catalytic rate of chemical reactions up to 100,000,000,000-fold over the uncatalyzed reaction .
</item 18>

<item 19>
DNA
In contrast prokaryotes ( bacteria and archaea ) store their DNA only in the cytoplasm . Within the eukaryotic chromosomes , chromatin proteins such as histones
compact and organize DNA . These compact structures guide the interactions between DNA and other proteins , helping control which parts of the DNA are
transcribed . DNA was first isolated by Friedrich Miescher in 1869 . Its molecular structure was first identified by James Watson and Francis Crick at the
Cavendish Laboratory within the University of Cambridge in 1953 , whose model - building efforts were guided by X-ray diffraction data acquired by Raymond
Gosling , who was a post-graduate student of Rosalind Franklin . DNA is used by researchers as a molecular tool to explore physical laws and theories , such as
the ergodic theorem and the theory of elasticity . The unique material properties of DNA have made it an attractive molecule for material scientists and
engineers interested in micro - and nano - fabrication . Among notable advances in this field are DNA origami and DNA - based hybrid materials .
</item 19>

<item 20>
DNA
DNA - wikipedia DNA Jump to : navigation , search For a non-technical introduction to the topic , see Introduction to genetics . For other uses , see DNA (
disambiguation ) . The structure of the DNA double helix . The atoms in the structure are colour - coded by element and the detailed structures of two base
pairs are shown in the bottom right . The structure of part of a DNA double helix Deoxyribonucleic acid ( / diˈɒksiˌraɪboʊnjʊˈkliːɪk , - ˈkleɪ. ɪk / ( listen )
; DNA ) is a thread - like chain of nucleotides carrying the genetic instructions used in the growth , development , functioning and reproduction of all known
living organisms and many viruses . DNA and ribonucleic acid ( RNA ) are nucleic acids ; alongside proteins , lipids and complex carbohydrates ( polysaccharides
) , they are one of the four major types of macromolecules that are essential for all known forms of life . Most DNA molecules consist of two biopolymer strands
coiled around each other to form a double helix .
</item 20>
=== END ITEM id=1501858a00146a0d ===
