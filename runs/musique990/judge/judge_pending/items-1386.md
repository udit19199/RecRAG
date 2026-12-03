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

=== ITEM id=35b8c794a16f0383 ===
Gold sentences and facts:
Sentence 0: Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland. In 1655, a Dutch military campaign led by New Netherland Director-General Peter Stuyvesant took control of the Swedish colony, ending its claim to independence, although the Swedish and Finnish settlers continued to have their own militia, religion, and court, and to enjoy substantial autonomy under the Dutch. The English conquered the New Netherland colony in 1664, but the situation did not really change until 1682, when the area was included in William Penn's charter for Pennsylvania.
  Fact 0.0: Europeans came to the Delaware Valley in the early 17th century.
  Fact 0.1: The first settlements in the Delaware Valley were founded by the Dutch.
  Fact 0.2: In 1623, the Dutch built Fort Nassau on the Delaware River opposite the Schuylkill River.
  Fact 0.3: Fort Nassau was in what is now Brooklawn, New Jersey.
  Fact 0.4: The Dutch considered the entire Delaware River valley to be part of their New Netherland colony.
  Fact 0.5: In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina.
  Fact 0.6: Fort Christina is present-day Wilmington, Delaware.
  Fact 0.7: The Swedish settlers quickly spread out in the valley.
  Fact 0.8: In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland.
  Fact 0.9: In 1648, the Dutch built Fort Beversreede on the west bank of the Delaware.
  Fact 0.10: Fort Beversreede was south of the Schuylkill, near the present-day Eastwick section of Philadelphia.
  Fact 0.11: The Dutch built Fort Beversreede to reassert their dominion over the area.
  Fact 0.12: The Swedes responded by building Fort Nya Korsholm.
  Fact 0.13: Fort Nya Korsholm was named New Korsholm after a town that is now in Finland.
  Fact 0.14: In 1655, a Dutch military campaign led by New Netherland Director-General Peter Stuyvesant took control of the Swedish colony.
  Fact 0.15: The 1655 Dutch campaign ended the Swedish colony's claim to independence.
  Fact 0.16: After 1655, the Swedish and Finnish settlers continued to have their own militia, religion, and court.
  Fact 0.17: The Swedish and Finnish settlers enjoyed substantial autonomy under the Dutch.
  Fact 0.18: The English conquered the New Netherland colony in 1664.
  Fact 0.19: The situation did not really change until 1682.
  Fact 0.20: In 1682, the area was included in William Penn's charter for Pennsylvania.
Sentence 1: At Seven, commonly stylised as @Seven, was a New Zealand comedy show where Petra Bagust and other comedians present the "real news" from the last 24 hours from New Zealand and the rest of the world. The show replaced "Campbell Live", a New Zealand current-affairs program for the Summer Holidays in 2009/2010 whilst "Campbell Live" took a break. "@Seven" finished for the 2009/2010 summer holiday break on 22 January 2010 and was replaced with the normal TV3 7pm show, "Campbell Live". "@Seven" did not return the following summer break instead TV3 screened re-runs of "Modern Family".
  Fact 1.0: At Seven, commonly stylised as @Seven, was a New Zealand comedy show.
  Fact 1.1: On At Seven, Petra Bagust and other comedians presented the 'real news' from the last 24 hours from New Zealand and the rest of the world.
  Fact 1.2: At Seven replaced Campbell Live, a New Zealand current-affairs program, for the Summer Holidays in 2009/2010 while Campbell Live took a break.
  Fact 1.3: At Seven finished for the 2009/2010 summer holiday break on 22 January 2010.
  Fact 1.4: At Seven was replaced with the normal TV3 7pm show, Campbell Live.
  Fact 1.5: At Seven did not return the following summer break.
  Fact 1.6: Instead, TV3 screened re-runs of Modern Family during the following summer break.
Sentence 2: The history of New Zealand dates back at least 700 years to when it was discovered and settled by Polynesians, who developed a distinct Māori culture centred on kinship links and land. The first European explorer to sight New Zealand was Dutch navigator Abel Tasman on 13 December 1642. The Dutch were also the first non-natives to explore and chart New Zealand's coastline. Captain James Cook, who reached New Zealand in October 1769 on the first of his three voyages, was the first European explorer to circumnavigate and map New Zealand. From the late 18th century, the country was regularly visited by explorers and other sailors, missionaries, traders and adventurers. In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs, bringing New Zealand into the British Empire and giving Māori the same rights as British subjects. There was extensive British settlement throughout the rest of the century and into the early part of the next century. War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā (European) ownership, and most Māori subsequently became impoverished.
  Fact 2.0: The history of New Zealand dates back at least 700 years.
  Fact 2.1: New Zealand was discovered and settled by Polynesians.
  Fact 2.2: The Polynesians who settled New Zealand developed a distinct Māori culture centred on kinship links and land.
  Fact 2.3: The first European explorer to sight New Zealand was Dutch navigator Abel Tasman, on 13 December 1642.
  Fact 2.4: The Dutch were the first non-natives to explore and chart New Zealand's coastline.
  Fact 2.5: Captain James Cook reached New Zealand in October 1769 on the first of his three voyages.
  Fact 2.6: Captain James Cook was the first European explorer to circumnavigate and map New Zealand.
  Fact 2.7: From the late 18th century, the country was regularly visited by explorers and other sailors, missionaries, traders and adventurers.
  Fact 2.8: In 1840, the Treaty of Waitangi was signed between the British Crown and various Māori chiefs.
  Fact 2.9: The Treaty of Waitangi brought New Zealand into the British Empire.
  Fact 2.10: The Treaty of Waitangi gave Māori the same rights as British subjects.
  Fact 2.11: There was extensive British settlement throughout the rest of the 19th century and into the early part of the next century.
  Fact 2.12: War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā (European) ownership.
  Fact 2.13: Most Māori subsequently became impoverished.

Retrieved items:
<item 1>
Dark Run
Dark Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through Union Township.
The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class D Wild Trout Waters. Eight species of
fish inhabit the stream. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the main soil is the Leck Kill soil. The stream
has several unnamed tributaries.
</item 1>

<item 2>
Valley Girls
"Valley Girls" is the twenty-fourth episode of the second season of The CW television series "Gossip Girl". The episode served as a backdoor pilot for a
potential "Gossip Girl" spin-off series set in the 1980s, entitled "Valley Girls". The episode was directed by Mark Piznarski and written by Josh Schwartz and
Stephanie Savage (this was the first episode of the series since "Much 'I Do' About Nothing" to be co-written by Schwartz). It was filmed on location in New
York City, New York and in Los Angeles, California. References to elements of 1980s popular culture were heavily accentuated in the episode, which the producers
hoped would bridge the generation gap between the characters and audience. "Valley Girls" aired on the CW in the United States on May 11, 2009 and was viewed
live by an audience of 2.31 million Americans. Although the episode received generally positive reviews, the spin-off series was not picked up.
</item 2>

<item 3>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 3>

<item 4>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 4>

<item 5>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 5>

<item 6>
Seven Seconds (TV series)
Seven Seconds is an American crime drama web television series that follows the people involved in investigating the death of a young black boy and the boy's
family as they reel after the loss. Veena Sud is the series' creator and executive producer / showrunner, and Gavin O'Connor is the director and executive
producer. The series, produced by Fox 21 Television Studios, is based on the Russian movie The Major (2013), written and directed by Yuri Bykov. The first
season, consisting of 10 episodes, was released on Netflix on February 23, 2018.
</item 6>

<item 7>
Exit 57
Exit 57 is a 30-minute sketch comedy series that aired on the American television channel Comedy Central from 1995 to 1996; its cast was composed of comedians
Amy Sedaris, Paul Dinello, Stephen Colbert, Jodi Lennon, and Mitch Rouse, all of whom had previously studied improv at The Second City in Chicago. In 1999
Sedaris, Dinello, Colbert and Rouse would also create the Comedy Central show "Strangers with Candy".
</item 7>

<item 8>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 8>

<item 9>
Pagan Creek Dike
Pagan Creek Dike is a historic causeway located at Lewes, Sussex County, Delaware. It is about 700 feet long, nine to ten feet wide at the top, constructed of
clay and loam piled atop a sand footing, which rests on marsh mud. In some places, the dike still rises about two feet above the level of the adjacent marsh. It
is dated to the mid- to late-17th century, and is one of the oldest surviving road structures in Delaware. It was apparently built by the Dutch settlers to
connect the Dutch West India Company fort with the hinterland beyond Pagan Creek.
</item 9>

<item 10>
George W. Childs Recreation Site
The George W. Childs Recreation Site is a former Pennsylvania state park that is the site of a number of cascade waterfalls along Dingmans Creek; it has been
part of the Delaware Water Gap National Recreation Area since 1983. It is located in Dingmans Ferry in Delaware Township, Pike County, Pennsylvania and is named
for the late newspaper publisher George William Childs, whose widow deeded the land to the Commonwealth of Pennsylvania in 1912. The site contains three main
waterfalls: Factory Falls, Fulmer Falls and Deer Leap Falls and is a few miles upstream from Dingmans Falls and Silverthread Falls.
</item 10>

<item 11>
Fort Delaware State Park
Fort Delaware State Park is a Delaware state park on Pea Patch Island in New Castle County, Delaware, in the United States. A fortress was built on Pea Patch
Island by the United States Army in 1815, near the conclusion of the War of 1812, to protect the harbors of Wilmington, Delaware and Philadelphia, Pennsylvania.
The fort was burned and rebuilt in the years prior to the American Civil War, and soon after the start of the war the fort was converted to a Prisoner of War
camp. Fort Delaware continued to protect the mouth of the Delaware River through World War I and II. Pea Patch Island and Fort Delaware was declared surplus
land by the United States Department of Defense in 1945.
</item 11>

<item 12>
Here and Now (1992 TV series)
Here and Now is an American television sitcom that aired on NBC from September 19, 1992 to January 2, 1993. The series starred Malcolm-Jamal Warner in the lead
role, who prior to this series co-starred in "The Cosby Show" which ended its run in April 1992. Bill Cosby served as one of the show's executive producers
along with Warner serving as executive consultant credited as M.J. Warner. The song "Tennessee" by Arrested Development was used as the show's theme song.
</item 12>

<item 13>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 13>

<item 14>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 14>

<item 15>
Calle 7 (season 2)
The second season of Calle 7 began on Monday, August 3 of 2009. The new competitors were presented, and called "Challenging Team", they will team up to compete
against the well known "Team Calle 7" that includes the first season winner Francisco "Chapu" Puelles. The competition system is the same as the one utilized in
the first season; On Mondays and Wednesdays, the two teams compete in three events, each worth 100, 200 and 300 points. The winner of those days is saved from
competing in elimination, while the loser has to compete among themselves on Tuesdays and Thursdays to elect a nominated team member. The elimination
competition is on Fridays, and the loser leaves Calle 7 for ever. This season is formally presented Jean Philippe Cretton as the co-host of Calle 7.
</item 15>

<item 16>
The Dukes of Hazzard
The Dukes of Hazzard Genre Action / Adventure Family Comedy - drama Created by Gy Waldron and Jerry Rushing Starring Tom Wopat John Schneider Catherine Bach
Denver Pyle Rick Hurst Sonny Shroyer Ben Jones James Best Sorrell Booke Waylon Jennings Byron Cherry Christopher Mayer Narrated by Waylon Jennings Opening theme
``Good Ol 'Boys ''performed by Waylon Jennings Country of origin United States Original language (s) English No. of seasons 7 No. of episodes 147 (list of
episodes) Production Camera setup Single - camera Running time 45 -- 49 minutes Production company (s) Paul R. Picard Productions and Piggy Productions, Inc.
(season 1) Lou Step Productions (seasons 2 -- 7) Warner Bros. Television Distributor Warner Bros. Television Distribution Release Original network CBS Audio
format Mono Original release January 26, 1979 (1979 - 01 - 26) -- February 8, 1985 (1985 - 02 - 08) Chronology Followed by The Dukes The Dukes of Hazzard:
Reunion!
</item 16>

<item 17>
Philadelphia
Historically, Philadelphia sourced its water by the Fairmount Water Works, the nation's first major urban water supply system. In 1909, Water Works was
decommissioned as the city transitioned to modern sand filtration methods. Today, the Philadelphia Water Department (PWD) provides drinking water, wastewater
collection, and stormwater services for Philadelphia, as well as surrounding counties. PWD draws about 57 percent of its drinking water from the Delaware River
and the balance from the Schuylkill River. The public wastewater system consists of three water pollution control plants, 21 pumping stations, and about 3,657
miles of sewers. A 2007 investigation by the Environmental Protection Agency found elevated levels of Iodine-131 in the city's potable water.[citation needed]
In 2012, the EPA's readings discovered that the city had the highest readings of I-131 in the nation. The city campaigned against an Associated Press report
that the high levels of I-131 were the results of local gas drilling in the Upper Delaware River.[citation needed]
</item 17>

<item 18>
Valley Girls
``Valley Girls ''provides insight on the mysterious past of character Lily van der Woodsen (played by Kelly Rutherford as an adult and Brittany Snow as a
teenager) through a series of flashbacks to her life as a teenager in the 1980s. In the past, Lily runs away from her wealthy parents to live in the San
Fernando Valley with her sister Carol Rhodes (Krysten Ritter), the black sheep of the family. In the present, Lily's daughter Serena van der Woodsen (Blake
Lively) rebels against her mother while her classmates prepare for the Prom. The episode introduces the main cast of Valley Girls as guest actors.
</item 18>

<item 19>
Philadelphia
Philadelphia is home to many national historical sites that relate to the founding of the United States. Independence National Historical Park is the center of
these historical landmarks being one of the country's 22 UNESCO World Heritage Sites. Independence Hall, where the Declaration of Independence was signed, and
the Liberty Bell are the city's most famous attractions. Other historic sites include homes for Edgar Allan Poe, Betsy Ross, and Thaddeus Kosciuszko, early
government buildings like the First and Second Banks of the United States, Fort Mifflin, and the Gloria Dei (Old Swedes') Church. Philadelphia alone has 67
National Historic Landmarks, the third most of any city in the country.
</item 19>

<item 20>
Family Guy (season 7)
Family Guy's seventh season first aired on the Fox network in sixteen episodes from September 28, 2008 to May 17, 2009 before being released as two DVD box sets
and syndicated. The animated television series follows the dysfunctional Griffin family (father Peter, mother Lois, daughter Meg, son Chris, baby Stewie and
their anthropomorphic dog Brian), who reside in the town of Quahog. The show features the voices of series creator Seth MacFarlane, Alex Borstein, Seth Green,
and Mila Kunis in the roles of the Griffin family. The executive producers for the seventh season were MacFarlane, Danny Smith, David Goodman and Chris
Sheridan. Goodman and Sheridan served as showrunners for season seven.
</item 20>

<item 21>
New Netherland
who had been dispatched to secure the valley. Many Dutch settlers were sold into slavery in Virginia on Carr's orders, and an entire Mennonite settlement was
wiped out, led by Pieter Corneliszoon Plockhoy near modern Lewes, Delaware. The 1667 Treaty of Breda ended the Second Anglo - Dutch War; the Dutch did not press
their claims on New Netherland, and the status quo was maintained, with the Dutch occupying Suriname and the nutmeg island of Run.
</item 21>

<item 22>
The Dinosaurs!
The Dinosaurs!, American television miniseries produced by WHYY-TV for PBS in 1992, featuring some of the then-modern theories about dinosaurs and how they
lived. It aired four episodes from November 22 to November 25, 1992.
</item 22>

<item 23>
History of Maryland
The recorded history of Maryland dates back to when Europeans began exploring the area, starting with the Italian / Venetian John Cabot (c. 1450 -- c. 1500),
exploring the coast of the continent of North America for England in 1498. The first European settlements were made in 1634, when the English arrived in
significant numbers and created a permanent colony. Maryland was notable for having been established with religious freedom for Roman Catholics. Like other
colonies of the Chesapeake Bay, its economy was based on tobacco as a commodity crop, cultivated primarily by African slave labor, although many young people
came from Britain as indentured servants in the early years.
</item 23>

<item 24>
Dutch language
Until roughly the 16th century, speakers of all the varieties of the West Germanic languages from the mouth of the Rhine to the Alps had been accustomed to
refer to their native speech as Dietsch, (Neder)duyts or some other cognate of theudisk. This let inevitably to confusion since similar terms referred to
different languages. Therefore, in the 16th century, a differentiation took place. Owing to Dutch commercial and colonial rivalry in the 16th and 17th
centuries, the English term came to refer exclusively to the Dutch. A notable exception is Pennsylvania Dutch, which is a West Central German variety called
Deitsch by its speakers. Jersey Dutch, on the other hand, as spoken until the 1950s in New Jersey, is a Dutch-based creole.
</item 24>

<item 25>
Jersey Shore (TV series)
Jersey Shore is an American reality television series which ran on MTV from December 3, 2009 to December 20, 2012 in the United States. The series follows the
lives of eight housemates spending their summer at the Jersey Shore in the U.S. state of New Jersey. Season 2 followed the cast escaping the cold northeast
winter to Miami Beach, Florida, with Season 3 returning to the Jersey Shore. The fourth season, filmed in Italy, premiered on August 4, 2011. The show returned
for a fifth season, at Seaside Heights, New Jersey on January 5, 2012. The fifth - season finale aired on March 15, 2012. On March 19, 2012, MTV confirmed that
the series would return for their sixth season. On August 30, 2012, MTV announced that the Jersey Shore would end after the sixth season, which premiered on
October 4. The series finale aired on December 20, 2012.
</item 25>

<item 26>
American Bandstand
"American Bandstand" premiered locally in late March 1950 as Bandstand on Philadelphia television station WFIL-TV Channel 6 (now WPVI-TV), as a replacement for
a weekday movie that had shown predominantly British films. Hosted by Bob Horn as a television adjunct to his radio show of the same name on WFIL radio,
"Bandstand" mainly featured short musical films produced by Snader Telescriptions and Official Films, with occasional studio guests. This incarnation was an
early predecessor of sorts of the music video shows that became popular in the 1980s, featuring films that are themselves the ancestors of music videos.
</item 26>

<item 27>
Signing of the United States Declaration of Independence
The signing of the United States Declaration of Independence occurred primarily on August 2, 1776 at the Pennsylvania State House, Independence Hall in
Philadelphia, Pennsylvania. The 56 delegates to the Second Continental Congress represented the 13 former colonies which had declared themselves the ``United
States of America, ''and they endorsed the Declaration of Independence which the Congress had approved on July 4, 1776. The Declaration proclaimed that the
former Thirteen Colonies then at war with Great Britain were now a sovereign, independent nation and thus no longer a part of the British Empire. The signers'
names are grouped by state, with the exception of President of the Continental Congress John Hancock; the states are arranged geographically from north to
south.
</item 27>

<item 28>
This Is Us
Most episodes feature a storyline taking place in the present (2016 -- 2018, contemporaneous with airing) and a storyline taking place at a set time in the
past; but some episodes are set in one time period or use multiple flashback time periods. Flashbacks often focus on Jack and Rebecca c. 1980 both before and
after their babies' birth, or on the family when the Big Three are children (at least ages 8 -- 10) or adolescents; these scenes usually take place in
Pittsburgh, where the Big Three are born and raised. Various other time periods and locations have also served as settings. Recently, the show has flashed back
to follow the lives of newer characters, such as Randall's foster child, Deja. As adults, Kate lives in Los Angeles, Randall and his family are in New Jersey,
and Kevin relocates from Los Angeles to New York City.
</item 28>

<item 29>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 29>

<item 30>
Philadelphia
Southeastern Pennsylvania was assigned the 215 area code in 1947 when the North American Numbering Plan of the "Bell System" went into effect. The geographic
area covered by the code was split nearly in half in 1994 when area code 610 was created, with the city and its northern suburbs retaining 215. Overlay area
code 267 was added to the 215 service area in 1997, and 484 was added to the 610 area in 1999. A plan in 2001 to introduce a third overlay code to both service
areas (area code 445 to 215, area code 835 to 610) was delayed and later rescinded.
</item 30>

<item 31>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 31>

<item 32>
@Seven
At Seven, commonly stylised as @Seven, was a New Zealand comedy show where Petra Bagust and other comedians present the "real news" from the last 24 hours from
New Zealand and the rest of the world. The show replaced "Campbell Live", a New Zealand current-affairs program for the Summer Holidays in 2009/2010 whilst
"Campbell Live" took a break. "@Seven" finished for the 2009/2010 summer holiday break on 22 January 2010 and was replaced with the normal TV3 7pm show,
"Campbell Live". "@Seven" did not return the following summer break instead TV3 screened re-runs of "Modern Family".
</item 32>

<item 33>
John de Lancie
John de Lancie (born March 20, 1948) is an American actor, comedian, director, producer, writer, singer, musician, and voice artist, best known for his role as
Q in Star Trek: The Next Generation (1987 -- 94), Star Trek: Deep Space Nine (1993 -- 99), and Star Trek: Voyager (1995 -- 2001) and the voice of Discord in My
Little Pony: Friendship Is Magic (2010 -- present).
</item 33>

<item 34>
Victoria (Australia)
After the founding of the colony of New South Wales in 1788, Australia was divided into an eastern half named New South Wales and a western half named New
Holland, under the administration of the colonial government in Sydney. The first European settlement in the area later known as Victoria was established in
October 1803 under Lieutenant-Governor David Collins at Sullivan Bay on Port Phillip. It consisted of 402 people (5 Government officials, 9 officers of marines,
2 drummers, and 39 privates, 5 soldiers' wives, and a child, 307 convicts, 17 convicts' wives, and 7 children). They had been sent from England in HMS Calcutta
under the command of Captain Daniel Woodriff, principally out of fear that the French, who had been exploring the area, might establish their own settlement and
thereby challenge British rights to the continent.
</item 34>

<item 35>
Philabundance
Philabundance is a non-profit food bank that serves the Philadelphia and Delaware Valley region of Pennsylvania, United States. It is the largest such
organization in the region.
</item 35>

<item 36>
Philadelphia
In 1655, a Dutch military campaign led by New Netherland Director-General Peter Stuyvesant took control of the Swedish colony, ending its claim to independence,
although the Swedish and Finnish settlers continued to have their own militia, religion, and court, and to enjoy substantial autonomy under the Dutch. The
English conquered the New Netherland colony in 1664, but the situation did not really change until 1682, when the area was included in William Penn's charter
for Pennsylvania.
</item 36>

<item 37>
Barney Miller
Barney Miller is an American sitcom set in a New York City Police Department police station on East 6th St in Greenwich Village. The series was broadcast from
January 23, 1975, to May 20, 1982, on ABC. It was created by Danny Arnold and Theodore J. Flicker. Noam Pitlik directed the majority of the episodes.
</item 37>

<item 38>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 38>

<item 39>
British Empire
England's first permanent settlement in the Americas was founded in 1607 in Jamestown, led by Captain John Smith and managed by the Virginia Company. Bermuda
was settled and claimed by England as a result of the 1609 shipwreck there of the Virginia Company's flagship, and in 1615 was turned over to the newly formed
Somers Isles Company. The Virginia Company's charter was revoked in 1624 and direct control of Virginia was assumed by the crown, thereby founding the Colony of
Virginia. The London and Bristol Company was created in 1610 with the aim of creating a permanent settlement on Newfoundland, but was largely unsuccessful. In
1620, Plymouth was founded as a haven for puritan religious separatists, later known as the Pilgrims. Fleeing from religious persecution would become the motive
of many English would-be colonists to risk the arduous trans-Atlantic voyage: Maryland was founded as a haven for Roman Catholics (1634), Rhode Island (1636) as
a colony tolerant of all religions and Connecticut (1639) for Congregationalists. The Province of Carolina was founded in 1663.
</item 39>

<item 40>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 40>

<item 41>
Philadelphia
The Philadelphia dialect, which is spread throughout the Delaware Valley and South Jersey, is part of Mid-Atlantic American English, and as such it is identical
in many ways to the Baltimore dialect. Unlike the Baltimore dialect, however, the Philadelphia accent also shares many similarities with the New York accent.
Thanks to over a century of linguistics data collected by researchers at the University of Pennsylvania, the Philadelphia dialect under sociolinguist William
Labov has been one of the best-studied forms of American English.[f]
</item 41>

<item 42>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 42>

<item 43>
New Netherland
On August 27, 1664, four English frigates led by Richard Nicolls sailed into New Amsterdam's harbor and demanded New Netherland's surrender. They met no
resistance because numerous citizens' requests had gone unheeded for protection by a suitable Dutch garrison against ``the deplorable and tragic massacres ''by
the natives. That lack of adequate fortification, ammunition, and manpower made New Amsterdam defenseless, as well as the indifference from the West India
Company to previous pleas for reinforcement of men and ships against`` the continual troubles, threats, encroachments and invasions of the English neighbors.''
Stuyvesant negotiated successfully for good terms from his ``too powerful enemies ''. In the Articles of Transfer, he and his council secured the principle of
religious tolerance in Article VIII, which assured that New Netherlanders`` shall keep and enjoy the liberty of their consciences in religion'' under English
rule. The Articles were largely observed in New Amsterdam and the Hudson River Valley, but they were immediately violated by the English along the Delaware
River, where pillaging, looting, and arson were undertaken under the orders of English officer Sir Robert Carr, Kt.
</item 43>

<item 44>
Greeks
The Denyen seem to have been inhabitants of the city Adana in Cilicia. Pottery similar to that of Mycenae itself has been found in Tarsus of Cilicia and it
seems that some refugees from the Aegean went there after the collapse of the Mycenean civilization. These Cilicians seem to have been called Dananiyim, the
same word as Danaoi who attacked Egypt in 1191 BC along with the Quaouash (or Weshesh) who may be Achaeans. They were also called Danuna according to a Hittite
inscription and the same name is mentioned in the Amarna letters. Julius Pokorny reconstructs the name from the PIE root da:-: "flow, river", da:-nu: "any
moving liquid, drops", da: navo "people living by the river, Skyth. nomadic people (in Rigveda water-demons, fem.Da:nu primordial goddess), in Greek Danaoi,
Egypt. Danuna". It is also possible that the name Danaans is pre-Greek.
</item 44>

<item 45>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 45>

<item 46>
Nassau Valley Vineyards
Nassau Valley Vineyards was the first winery in the state of Delaware in the United States, and is currently the largest in the state. When jazz singer Peggy
Raley decided to open a winery in Delaware, she first had to get the local state legislature to pass a law allowing wineries in the state. By 1991 she drafted
the necessary legislation, and she obtained a license and opened the vineyard in 1993. Until October 2007, when Pizzadili Winery opened, it was the first and
only winery in the state. There are eight acres of property at the site, and it caters to the beach-bound tourist traffic in the area.
</item 46>

<item 47>
British Empire
The Province of Carolina was founded in 1663. With the surrender of Fort Amsterdam in 1664, England gained control of the Dutch colony of New Netherland,
renaming it New York. This was formalised in negotiations following the Second Anglo-Dutch War, in exchange for Suriname. In 1681, the colony of Pennsylvania
was founded by William Penn. The American colonies were less financially successful than those of the Caribbean, but had large areas of good agricultural land
and attracted far larger numbers of English emigrants who preferred their temperate climates.
</item 47>

<item 48>
Mill Tract Farm
Mill Tract Farm, also known as the George Boone Homestead, is a historic house and farm complex located in Exeter Township, Berks County, Pennsylvania. The
original section of the house was built about 1750, with a western addition built about 1790 and rear additions completed between 1790 and 1820. It is a
two-story, five-bay, L-shaped fieldstone dwelling in the Georgian style. Also on the property are a -story, stone grist mill (c. 1728); early-19th-century,
-story, fieldstone tenant house; large, late-18th-century stone-and-frame barn; stone pig pen; and two-story, stone horse barn. The grist mill was purportedly
built by George Boone, III, grandfather of frontiersman Daniel Boone, who received the original land grant.
</item 48>

<item 49>
Dutch language
In the United States, an almost extinct dialect of Dutch, Jersey Dutch, spoken by descendants of 17th-century Dutch settlers in Bergen and Passaic counties, was
still spoken as late as 1921. Other Dutch-based creole languages once spoken in the Americas include Mohawk Dutch (in Albany, New York), Berbice (in Guyana),
Skepi (in Essequibo, Guyana) and Negerhollands (in the United States Virgin Islands). Pennsylvania Dutch is not a member of the set of Dutch dialects and is
less misleadingly called Pennsylvania German.
</item 49>
=== END ITEM id=35b8c794a16f0383 ===
