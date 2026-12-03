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

=== ITEM id=0e7c69c43ed7561f ===
Gold sentences and facts:
Sentence 0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 0.0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark.
  Fact 0.1: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 0.2: Fort Hill was the home from 1825-50 of John C. Calhoun, a leading national politician of the period.
  Fact 0.3: Fort Hill is now a museum and library maintained in the memory of John C. Calhoun.
Sentence 1: Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia. The facility is located on the campus of Savannah State University and is named in honor of Theodore Wright who served as the Tiger's head football coach from 1947-1949.
  Fact 1.0: Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia.
  Fact 1.1: Ted Wright Stadium is located on the campus of Savannah State University.
  Fact 1.2: Ted Wright Stadium is named in honor of Theodore Wright.
  Fact 1.3: Theodore Wright served as the Tigers' head football coach from 1947-1949.
Sentence 2: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 2.0: Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries in March's Super Tuesday.
  Fact 2.1: Kerry won the Minnesota caucuses in March's Super Tuesday.
  Fact 2.2: Dean withdrew from the race two weeks before Super Tuesday.
  Fact 2.3: Dean, despite having withdrawn from the race, won his home state of Vermont.
  Fact 2.4: Edwards finished only slightly behind Kerry in Georgia.
  Fact 2.5: Edwards failed to win a single state other than South Carolina.
  Fact 2.6: Edwards chose to withdraw from the presidential race.
  Fact 2.7: Sharpton followed Edwards in withdrawing from the presidential race a couple weeks later.
  Fact 2.8: Kuninch did not leave the race officially until July.
Sentence 3: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 3.0: Clemson University has 23,406 students.
  Fact 3.1: University of South Carolina has 34,618 students.
  Fact 3.2: Clemson University is located in Clemson.
  Fact 3.3: University of South Carolina is located in Columbia.
  Fact 3.4: Clemson University's school colors are Clemson Orange and Regalia.
  Fact 3.5: University of South Carolina's school colors are Garnet and Black.
  Fact 3.6: Clemson University's nickname is Tigers.
  Fact 3.7: University of South Carolina's nickname is Gamecocks.
  Fact 3.8: Clemson University's mascot is The Tiger and The Tiger Cub.
  Fact 3.9: University of South Carolina's mascot is Cocky.
  Fact 3.10: Clemson University has 5 National Championships.
  Fact 3.11: University of South Carolina has 10 National Championships.

Retrieved items:
<item 1>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 1>

<item 2>
Iron Bowl
For much of the 20th century, the game was played every year in Birmingham at Legion Field, with Alabama winning 34 games and Auburn 19. Four games were played
in Montgomery, Alabama, with each team winning two. Since 2000, the games have been played at Jordan -- Hare Stadium in Auburn every odd - numbered year and at
Bryant -- Denny Stadium in Tuscaloosa every even - numbered year. Auburn has a 9 -- 5 record in games played at Jordan -- Hare Stadium and a 7 -- 4 record in
games played in Tuscaloosa, with 5 of those wins coming at Bryant - Denny.
</item 2>

<item 3>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 3>

<item 4>
Ted Wright Stadium
Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia. The facility is located on the campus of Savannah State University and is named
in honor of Theodore Wright who served as the Tiger's head football coach from 1947-1949.
</item 4>

<item 5>
Longest NCAA Division I football winning streaks
In American college football the longest NCAA Division I winning streak is held by the University of Oklahoma Sooners, who won 47 consecutive games between 1953
and 1957. The longest FCS winning streak is held by the North Dakota State Bison who won 33 consecutive games between 2012 and 2014.
</item 5>

<item 6>
Penn State Nittany Lions football
Established in 1887, the Nittany Lions have achieved numerous on - field successes, the most notable of which include two consensus national championships (1982
and 1986), four Big Ten Conference Championships (in 1994, 2005, 2008, and 2016), and 48 appearances in college bowl games, with a postseason bowl record of 29
-- 17 -- 2. The team is also # 8 all - time in total - wins, one game behind Oklahoma and Alabama. The Nittany Lions play their home games at Beaver Stadium,
located on - campus in University Park, Pennsylvania. With an official seating capacity of 106,572, Beaver Stadium is the second - largest stadium in the
western hemisphere, behind only Michigan Stadium in Ann Arbor, Michigan. The team is currently coached by James Franklin.
</item 6>

<item 7>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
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
Missouri Western State University
Missouri Western State University was founded in 1915 as a two-year institution called St. Joseph Junior College and held courses in the original location of
Central High School at 13th and Patee. In 1933 when Central High School moved to its current location the junior college relocated to the Robidoux Polytechnic
High School building at 10th Street between Edmond and Charles. In 1917 it adopted the Griffon as its mascot.
</item 9>

<item 10>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 10>
=== END ITEM id=0e7c69c43ed7561f ===

=== ITEM id=409f3ddb015e512b ===
Gold sentences and facts:
Sentence 0: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 0.0: Charles Mingus was born in Nogales, Arizona.
  Fact 0.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 0.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 0.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 0.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 0.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 0.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 0.7: Charles Mingus's ancestors included German American, African American, and Native American people.
Sentence 1: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 1.0: The Tucson metro area is served by many local television stations.
  Fact 1.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 1.2: The Tucson DMA has 433,310 homes.
  Fact 1.3: The Tucson DMA's 433,310 homes are 0.39% of the total U.S.
  Fact 1.4: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 1.5: The major television networks serving Tucson include KVOA 4 (NBC).
  Fact 1.6: The major television networks serving Tucson include KGUN 9 (ABC).
  Fact 1.7: The major television networks serving Tucson include KMSB-TV 11 (Fox).
  Fact 1.8: The major television networks serving Tucson include KOLD-TV 13 (CBS).
  Fact 1.9: The major television networks serving Tucson include KTTU 18 (My Network TV).
  Fact 1.10: The major television networks serving Tucson include KWBA 58 (The CW).
  Fact 1.11: KUAT-TV 6 is a PBS affiliate run by the University of Arizona.
  Fact 1.12: KUAS 27 is a sister station of KUAT-TV 6.
Sentence 2: Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix. It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
  Fact 2.0: Tucson is located 118 mi (190 km) southeast of Phoenix.
  Fact 2.1: Tucson is located 60 mi (97 km) north of the United States–Mexico border.
  Fact 2.2: The 2010 United States Census put Tucson's population at 520,116.
  Fact 2.3: The 2010 United States Census put the Tucson metropolitan area population at 980,263.
  Fact 2.4: In 2009, Tucson ranked as the 32nd largest city in the United States.
  Fact 2.5: In 2009, Tucson ranked as the 52nd largest metropolitan area in the United States.
  Fact 2.6: Tucson is a major city in the Arizona Sun Corridor.
  Fact 2.7: Tucson is the largest city in southern Arizona.
  Fact 2.8: Tucson is the second largest city in Arizona, after Phoenix.
  Fact 2.9: Tucson is the largest city in the area of the Gadsden Purchase.
  Fact 2.10: As of 2015, the Greater Tucson Metro area had exceeded a population of 1 million.
Sentence 3: Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on three of the cuts and playing piano throughout.
  Fact 3.0: Oh Yeah is a 1962 album by jazz musician Charles Mingus.
  Fact 3.1: Oh Yeah was recorded in 1961.
  Fact 3.2: On Oh Yeah, Charles Mingus, the leader, sings on three of the cuts.
  Fact 3.3: On Oh Yeah, Charles Mingus plays piano throughout.
  Fact 3.4: Charles Mingus is mainly known as a bassist and composer.

Retrieved items:
<item 1>
WUOT
WUOT (91.9 FM) is the National Public Radio member station in Knoxville, Tennessee. Owned by the University of Tennessee, it airs a mix of news, classical music
and jazz, along with programming from NPR, American Public Media and Public Radio International. The station is also broadcast on HD radio. It primarily
features classical music programming, but carries NPR news programs daily, as well as jazz music for ninety minutes every weeknight and all evening on Fridays
and folk music Saturday evenings. Its studios are located in the Communications Building on the UT campus.
</item 1>

<item 2>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 2>

<item 3>
Show Your Bones
Show Your Bones is the second studio album by American indie rock band Yeah Yeah Yeahs, released on March 22, 2006 by Interscope Records. The album was
nominated for a Grammy Award for Best Alternative Music Album in 2007.
</item 3>

<item 4>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 4>

<item 5>
WOLR
WOLR (91.3 FM) is a Christian contemporary music formatted radio station licensed to serve the community of Lake City, Florida, United States. The station's
broadcast license is held by Faith Radio Network, Inc.
</item 5>

<item 6>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 6>

<item 7>
WOCA
WOCA is a commercial radio station in Ocala, Florida, broadcasting to the Ocala area on 1370 AM. WOCA broadcasts a variety of syndicated and
conservative-leaning programs, including "The Glenn Beck Program" and "The Clark Howard Show" each weekday, and Fox Sports Radio on weekends. The station also
produces shows for a number of local commentators. WOCA signed on on November 19, 1957 as WHYS. In 1959, the call letters were changed to WKOS. In 1965, the
station adopted a Top 40 format as WWKE. The station then switched to the current calls, WOCA in 1983.
</item 7>

<item 8>
Oh Yeah (Charles Mingus album)
Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on
three of the cuts and playing piano throughout.
</item 8>

<item 9>
WWBN
WWBN (101.5 FM, "Banana 101.5"), is a radio station broadcasting rock music to Flint and The Thumb areas of Michigan. Syndicated shows on Banana include the
morning comedy program "The Free Beer and Hot Wings Show", and music programs "Loudwire Nights with Toni Gonzalez " and "Hard Drive with Lou Brutus". It is also
the home of the weekly coach's show of the Ontario Hockey League's Flint Firebirds. It is owned by Townsquare Media and is a member of the Michigan Association
of Broadcasters.
</item 9>

<item 10>
WYYU
WYYU FM 104.5 ("Mixx 104-5", pronounced "mix one oh four five") is a radio station broadcasting an adult contemporary music format, and licensed to serve
Dalton, Georgia, United States. The station is owned by North Georgia Radio Group, L.P. and features programming from CBS Radio and Westwood One.
</item 10>

<item 11>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 11>

<item 12>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 12>

<item 13>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 13>

<item 14>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 14>

<item 15>
WEVS
WEVS (88.3 FM) is a radio station licensed to Nashua, New Hampshire and serving the southern part of the Manchester market. The station is owned by New
Hampshire Public Radio, and is an affiliate of their public radio network .
</item 15>

<item 16>
WHVW
WHVW (950 AM) is a radio station licensed to Hyde Park, New York that is noted for its eclectic format based on old-fashioned blues, jazz, country and Americana
music. In a time of corporate ownership of broadcast outlets, it is also one of only three Hudson Valley radio stations that are independently owned - the other
two being WTBQ in Warwick and WDST in Woodstock. WHVW broadcasts on 950 kHz with a power of 500 watts daytime and 57 watts nighttime from a tower located off
Route 9G in the Town of Hyde Park. Its studios are located at 316 Main Street in Poughkeepsie, New York.
</item 16>

<item 17>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 17>

<item 18>
WRVF
WRVF (101.5 FM, "101.5 The River") is an American adult contemporary music formatted radio station in Toledo, Ohio, owned by iHeartMedia, Inc. (formerly Clear
Channel Communications). The station boasts a signal that covers most of northwestern Ohio and southeastern Michigan and can be heard well in parts of the
Detroit area. The station is audible as far north as Sterling Heights, Michigan, as far east as Sandusky, Ohio, westward almost to the Indiana state line, and
almost as far south as Lima, Ohio. The 101.5 frequency has featured some form of soft music format for decades, evolving from easy listening into mainstream AC.
</item 18>

<item 19>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 19>

<item 20>
WHOS
WHOS (800 AM, "The Big Talker") is a radio station licensed to serve Decatur, Alabama, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Capstar TX Limited Partnership. WHOS is one of five stations in the Huntsville, Alabama, market owned by iHeartMedia, Inc.. The
station is also simulcast on WBHP at 1230 AM in Huntsville, a 106.5 FM broadcast translator in Huntsville, and on WQRV-HD2 (HD Radio). Its studios are located
in Madison, Alabama and its transmitter is located in West Decatur, Alabama.
</item 20>
=== END ITEM id=409f3ddb015e512b ===

=== ITEM id=ab1645ada86fa884 ===
Gold sentences and facts:
Sentence 0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 0.0: Casa Loma (Spanish for 'Hill House') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 0.1: Casa Loma is now a historic house museum and landmark.
  Fact 0.2: Casa Loma was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt.
  Fact 0.3: The architect of Casa Loma was E. J. Lennox.
  Fact 0.4: E. J. Lennox designed several other city landmarks.
  Fact 0.5: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 1: Sleep Is The Enemy is the third studio album by Canadian rock band Danko Jones. The album was released on February 17, 2006 in Europe and February 21 in Canada. The album was released in the US on May 23. "She's Drugs" was featured in the Swedish vampire film "Frostbiten". "Baby Hates Me" served as the theme song for WWE Backlash.
  Fact 1.0: Sleep Is The Enemy is the third studio album by Canadian rock band Danko Jones.
  Fact 1.1: Sleep Is The Enemy was released on February 17, 2006 in Europe.
  Fact 1.2: Sleep Is The Enemy was released in Canada on February 21.
  Fact 1.3: Sleep Is The Enemy was released in the US on May 23.
  Fact 1.4: 'She's Drugs' was featured in the Swedish vampire film Frostbiten.
  Fact 1.5: 'Baby Hates Me' served as the theme song for WWE Backlash.
Sentence 2: Danko Jones is a Canadian rock trio from Toronto, Ontario. The band consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox (drums). The band's rock music includes elements of punk and they are known for their humorous lyrics and energetic live shows.
  Fact 2.0: Danko Jones is a Canadian rock trio from Toronto, Ontario.
  Fact 2.1: The band Danko Jones consists of Danko Jones (vocals/guitar).
  Fact 2.2: The band Danko Jones consists of John 'JC' Calabrese (bass guitar).
  Fact 2.3: The band Danko Jones consists of Rich Knox (drums).
  Fact 2.4: The band's rock music includes elements of punk.
  Fact 2.5: The band is known for its humorous lyrics.
  Fact 2.6: The band is known for its energetic live shows.

Retrieved items:
<item 1>
Nick Bottom
Nick Bottom is a character in Shakespeare's "A Midsummer Night's Dream" who provides comic relief throughout the play. A weaver by trade, he is famously known
for getting his head transformed into that of a donkey by the elusive Puck. Bottom and Puck are the only two characters who converse with and progress the three
central stories in the whole play. Puck is first introduced in the fairies' story and creates the drama of the lovers' story by messing up who loves whom, and
places the donkey head on Bottom's in his story. Similarly, Bottom is performing in a play in his story intending it to be presented in the lovers' story, as
well as interacting with Titania in the fairies' story.
</item 1>

<item 2>
An-Nekhel Fortress
The Fortress of an-Nekhel is a Ksar (castle) located in the Nekhel Municipality of the Sinai Peninsula in Egypt. It holds a strategic location at the exact
center of the peninsula. Excavations at the site have revealed remains dating from Ancient Egypt. It has historically been an important stop and staging ground
for Muslim pilgrims undertaking the Hajj or Umra, holy Muslim pilgrimages.
</item 2>

<item 3>
Macbeth
While Duncan is asleep, Macbeth stabs him, despite his doubts and a number of supernatural portents, including a hallucination of a bloody dagger. He is so
shaken that Lady Macbeth has to take charge. In accordance with her plan, she frames Duncan's sleeping servants for the murder by placing bloody daggers on
them. Early the next morning, Lennox, a Scottish nobleman, and Macduff, the loyal Thane of Fife, arrive. A porter opens the gate and Macbeth leads them to the
king's chamber, where Macduff discovers Duncan's body. Macbeth murders the guards to prevent them from professing their innocence, but claims he did so in a fit
of anger over their misdeeds. Duncan's sons Malcolm and Donalbain flee to England and Ireland, respectively, fearing that whoever killed Duncan desires their
demise as well. The rightful heirs' flight makes them suspects and Macbeth assumes the throne as the new King of Scotland as a kinsman of the dead king. Banquo
reveals this to the audience, and while sceptical of the new King Macbeth, he remembers the witches' prophecy about how his own descendants would inherit the
throne; this makes him suspicious of Macbeth.
</item 3>

<item 4>
Stay Awake (Mike Scheidt album)
Stay Awake is the debut album from Middian and Yob lead-vocalist Mike Scheidt. It was released in June 2012 under Thrill Jockey records.
</item 4>

<item 5>
Edelweiss (song)
A performance by Jeanette Olsson is used as the opening sequence music for the Amazon Original Series The Man in the High Castle.
</item 5>

<item 6>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 6>

<item 7>
Armor for Sleep
Armor for Sleep was an American rock band from New Jersey, formed in 2001. They disbanded in 2009. Their final lineup consisted of lead vocalist, guitarist, and
songwriter Ben Jorgensen, lead guitarist PJ DeCicco, bassist Anthony DiIonno and drummer Nash Breen.
</item 7>

<item 8>
The Phantom of the Opera
In Paris in the 1880s, the Palais Garnier opera house is believed to be haunted by an entity known as the Phantom of the Opera, or simply the Opera Ghost. A
stagehand named Joseph Buquet is found hanged and the rope around his neck goes missing. At a gala performance for the retirement of the opera house's two
managers, a young little - known Swedish soprano, Christine Daaé, is called upon to sing in the place of the Opera's leading soprano, Carlotta, who is ill, and
her performance is an astonishing success. The Vicomte Raoul de Chagny, who was present at the performance, recognizes her as his childhood playmate and recalls
his love for her. He attempts to visit her backstage, where he hears a man complimenting her from inside her dressing room. He investigates the room once
Christine leaves, only to find it empty.
</item 8>

<item 9>
Arthur's Seat
Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335
million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky
crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and
the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
</item 9>

<item 10>
Xanax 25
Xanax 25 is an American alternative rock group that formed in New York, NY in 1991. The band was originally named Sleeper, but was renamed due to trademark
issues that arose. The band most often explained that they took the name after the brother to King Gelimer - "Zano". Xanax 25 found only modest success in their
home country, but were significantly more successful in the Moldavian republic. The band disbanded in 1997 under somewhat mysterious circumstances.
</item 10>

<item 11>
Monsterpiece Theater
While using Muppet characters to act out educational principles, primarily Grover and other Muppet monsters, "Monsterpiece Theater" is also a parody of the
similarly acclaimed PBS show "Masterpiece Theatre", now known simply as "Masterpiece". The theme song is also a modified version of "Fanfare-Rondeau", the
"Masterpiece" theme song, only with trumpets and a much more upbeat tempo.
</item 11>

<item 12>
Tenement (band)
Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded
output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and
high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable
punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
</item 12>

<item 13>
Xenomorph (band)
Xenomorph is a Dutch death metal band formed in 1994 in Leiden, the Netherlands. The band is named after the Xenomorphs, fictional extraterrestrial creatures
created by the Swiss artist H.R. Giger and used in the Alien franchise.
</item 13>

<item 14>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 14>

<item 15>
Robert Englund
Robert Barton Englund (born June 6, 1947) is an American actor, voice actor, singer, and director, best known for playing the infamous serial killer Freddy
Krueger in the Nightmare on Elm Street film series. He received a Saturn Award nomination for Best Supporting Actor for A Nightmare on Elm Street 3: Dream
Warriors in 1987 and A Nightmare on Elm Street 4: The Dream Master in 1988. Englund is a classically trained actor.
</item 15>

<item 16>
Krimulda Castle
The Krimulda Castle () is located just outside Sigulda, Sigulda municipality, Latvia and is a tourist attraction. The castle dates from the 14th century and was
destroyed in a war in 1601.
</item 16>

<item 17>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 17>

<item 18>
Queen (band)
Before forming Queen, Brian May and Roger Taylor had played together in a band named Smile. Freddie Mercury (then known by his birth name of Farrokh "Freddie"
Bulsara) was a fan of Smile and encouraged them to experiment with more elaborate stage and recording techniques. Mercury joined the band in 1970, suggested
"Queen" as a new band name, and adopted his familiar stage name. John Deacon was recruited prior to recording their eponymous debut album in 1973. Queen first
charted in the UK with their second album, Queen II, in 1974, but it was the release of Sheer Heart Attack later that year and A Night at the Opera in 1975
which brought them international success. The latter featured "Bohemian Rhapsody", which stayed at number one in the UK for nine weeks and popularised the music
video. Their 1977 album, News of the World, contained "We Will Rock You" and "We Are the Champions", which have become anthems at sporting events. By the early
1980s, Queen were one of the biggest stadium rock bands in the world.
</item 18>

<item 19>
The Last Sleep of Arthur in Avalon
The Last Sleep of Arthur in Avalon is a painting by Edward Burne-Jones, started in 1881. The massive painting measures 279 cm × 650 cm, and is widely considered
to be Burne-Jones's "magnum opus".
</item 19>

<item 20>
Sleep Is the Enemy
Sleep Is The Enemy is the third studio album by Canadian rock band Danko Jones. The album was released on February 17, 2006 in Europe and February 21 in Canada.
The album was released in the US on May 23. "She's Drugs" was featured in the Swedish vampire film "Frostbiten". "Baby Hates Me" served as the theme song for
WWE Backlash.
</item 20>

<item 21>
Fischerspooner
Fischerspooner is an electroclash duo and performance troupe formed in 1998 in New York City. The name is a combination of the founders' last names, Warren
Fischer and Casey Spooner.
</item 21>

<item 22>
Naked City (band)
Naked City was an avant-garde music group led by saxophonist and composer John Zorn. Active primarily in New York City from 1988 to 1993, Naked City was
initiated by Zorn as a "composition workshop" to test the limits of composition (and improvisation) in a traditional rock band lineup. Their music incorporated
elements of jazz, surf, progressive rock, classical, heavy metal, grindcore, country, punk rock, and other genres.
</item 22>

<item 23>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 23>

<item 24>
Katzenstein Castle
Katzenstein Castle is one of the oldest remaining Hohenstaufen castles in Germany. It is located in a borough that shares its name with the castle in the
Dischingen municipality of the Heidenheim district of Baden-Württemberg. The castle is open to visitors and contains several dining rooms as well as hotel
rooms.
</item 24>

<item 25>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 25>

<item 26>
Château de Chalmazel
The Château de Chalmazel, or Château des Talaru is a castle situated in the "commune" of Chalmazel, in the Loire "département" of France. It is located in the
Haut-Forez, between the towns of Saint-Étienne and Thiers. Its name in medieval times was "Saint-Jehan-des-Neiges". The castle dominates the valley of the
Lignon and it was built to be an impregnable fortress on the instructions of the Count of Forez.
</item 26>

<item 27>
Comfortably Numb
After leaving Pink Floyd, Waters first performed ``Comfortably Numb ''at the 1990 concert staging of The Wall -- Live in Berlin on 21 July 1990. The event's
purpose was to commemorate the fall of the Berlin Wall. Roger Waters sang lead, Van Morrison sang Gilmour's vocal parts backed by Rick Danko and Levon Helm of
The Band, with guitar solos by Rick Di Fonzo and Snowy White, and backup by the Rundfunk Orchestra & Choir. This version was used in the Academy Award - winning
2006 film The Departed, directed by Martin Scorsese. It is also heard in the TV show episode of The Sopranos, titled`` Kennedy and Heidi'', when Christopher
Moltisanti plays The Departed soundtrack on his car stereo before a serious accident. Van Morrison's 2007 compilation album, Van Morrison at the Movies --
Soundtrack Hits includes this version.
</item 27>

<item 28>
Pete Townshend Live BAM 1993
Pete Townshend Live BAM 1993 is a live recording by Pete Townshend. The music was recorded at the Brooklyn Academy of Music, Brooklyn, N.Y., on 7 August 1993
and a double CD released 11 August 2003 by UK company Eel Pie Recording Productions Ltd. The concert took place during Townshend's "Psychoderelict" tour and the
CD features the entire "Psychoderlict" performance as well as selections from Townshend's catalogue.
</item 28>

<item 29>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 29>

<item 30>
Streetlight Manifesto
Streetlight Manifesto is an American Ska punk band from New Brunswick, New Jersey formed in 2002. They released their first album, "Everything Goes Numb", which
was distributed by Victory Records, on August 26, 2003. The band headlined and sold out their first concert at Rutgers University in New Brunswick, New Jersey
on December 9, 2003. Several of Streetlight Manifesto's members were well known in the New Jersey third wave ska community for their roles in past ska punk
bands from that area, primarily Kalnoky's Catch 22 and fellow New Jersey band One Cool Guy.
</item 30>

<item 31>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 31>

<item 32>
Castle Rock (TV series)
Castle Rock is an upcoming American psychological horror web television series based on the stories of Stephen King, intertwining characters and themes from the
fictional town of Castle Rock. It is set to premiere in mid-2018 on Hulu.
</item 32>

<item 33>
Iron Maiden
Iron Maiden were formed on Christmas Day in 1975 by bassist Steve Harris shortly after he left his previous group, Smiler. Harris attributes the band's name to
a film adaptation of The Man in the Iron Mask from the novel by Alexandre Dumas, the title of which reminded him of the iron maiden torture device. After months
of rehearsal, Iron Maiden made their debut at St. Nicks Hall in Poplar on 1 May 1976, before taking up a semi-residency at the Cart and Horses Pub in Maryland
Point, Stratford.
</item 33>

<item 34>
Pidhirtsi Castle
Pidhirtsi Castle (; ) is a residential castle-fortress located in the village of Pidhirtsi in Lviv Oblast (province) western Ukraine, located eighty kilometers
east of Lviv. It was constructed by Guillaume Le Vasseur de Beauplan between 1635–1640 by order of the Polish-Lithuanian Commonwealth's Grand Crown Hetman
Stanisław Koniecpolski, on the place of the older fortress. The castle was then part of the Kingdom of Poland and it is regarded as the most valuable of
palace-garden complexes in the eastern borderlands (Kresy Wschodnie) of the former Polish-Lithuanian Commonwealth.
</item 34>

<item 35>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 35>

<item 36>
Things I Know to Be True
Things I Know To Be True is a theatre production produced by State Theatre Company South Australia and Frantic Assembly, directed by Geordie Brookman and Scott
Graham. It was written by Andrew Bovell and features the music of Nils Frahm. The play is naturalistic but features a great use of non-naturalistic physical
movement to emphasise the emotional connection between the characters - following the story of the Price Family and their problems. The play is set in Adelaide,
Australia, which is where the play held its World Premiere in May 2016. It subsequently toured the United Kingdom twice.
</item 36>

<item 37>
Beauty and the Beast (2017 film)
In Rococo - era France, an enchantress disguised as a beggar arrives at a ball and offers the host, a coldhearted prince, a rose for shelter. When he refuses,
she transforms him into a beast and his servants into household objects, and erases the castle from the memories of their loved ones. She casts a spell on the
rose and warns the prince that the curse will never lift unless he learns to love another, and earn their love in return, before the last petal falls.
</item 37>

<item 38>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 38>

<item 39>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 39>

<item 40>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 40>

<item 41>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994) as the main antagonist. The character is voiced by
Jeremy Irons while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his
singing voice. Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced
entirely by Cummings, and has a non speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role
of Scar was originated by John Vickery.
</item 41>

<item 42>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 42>

<item 43>
Peace Center
The Peace Center is a performing arts center located in Greenville, South Carolina. It is composed of a concert hall, theater, and amphitheatre. It is located
adjacent to Falls Park. It hosts over 300 events each year, including classical music, Broadway shows, and appearances by popular artists such as David
Copperfield.
</item 43>

<item 44>
Beauty and the Beast (2017 film)
In Rococo - era France, an enchantress disguised as an old beggar woman arrives at a castle during a ball and offers the host, a coldhearted prince, a rose for
shelter. When he refuses, she transforms him into a beast and his servants into household objects, and erases the castle from the memories of their loved ones.
She casts a spell on the rose and warns the prince that the curse will never lift unless he learns to love another, and earn their love in return, before the
last petal falls.
</item 44>

<item 45>
Kick Me
"Kick Me" is a song performed by American post-hardcore band Sleeping With Sirens released on November 10, 2014 on Epitaph Records. The song was produced by
John Feldmann and is the lead single off of the band's fourth studio album "Madness", released on March 17, 2015. The song marks the band's first release on
Epitaph Records following their departure from their former label Rise Records.
</item 45>

<item 46>
Thane to the Throne
Thane to the Throne is the fifth studio album released by American power metal band Jag Panzer, released in 2000. It is a concept album based on William
Shakespeare's Macbeth.
</item 46>

<item 47>
Castle on the Hill
``Castle on the Hill ''Single by Ed Sheeran from the album ÷ Released 6 January 2017 (2017 - 01 - 06) Format Digital download Recorded 2016 Genre Folk - pop pop
rock Length 4: 21 Label Asylum Atlantic Songwriter (s) Ed Sheeran Benjamin Levin Producer (s) Ed Sheeran Benny Blanco Ed Sheeran singles chronology`` Lay It All
on Me'' (2015) ``Castle on the Hill ''(2017)`` Shape of You'' (2017) ``Lay It All on Me ''(2015)`` Castle on the Hill'' (2017) ``Shape of You ''(2017) Music
video`` Castle on the Hill'' on YouTube
</item 47>

<item 48>
Bluebeard's Castle
Bluebeard's Castle (; literally: "The Blue-Bearded Duke's Castle") is a one-act expressionist opera by Hungarian composer Béla Bartók. The libretto was written
by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by Charles Perrault. The
opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard (), and his new wife Judith (); the two have just eloped and
Judith is coming home to Bluebeard's castle for the first time.
</item 48>

<item 49>
Sky Mirror
Sky Mirror is a public sculpture by artist Anish Kapoor. Commissioned by the Nottingham Playhouse, it is installed outside the theatre in Wellington Circus,
Nottingham, England. "Sky Mirror" is a -wide concave dish of polished stainless steel weighing and angled up towards the sky. Its surface reflects the
ever-changing environment.
</item 49>

<item 50>
Central Park Brass
Central Park Brass is a performing Quintet formed in 2002 to play an annual series of brass chamber music concerts in New York City’s Central Park.
</item 50>
=== END ITEM id=ab1645ada86fa884 ===

=== ITEM id=000345bc5f198e85 ===
Gold sentences and facts:
Sentence 0: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 0.0: Warner Bros. Records has the parent company Warner Music Group.
  Fact 0.1: Warner Bros. Records was founded on March 19, 1958.
  Fact 0.2: Warner Bros. Records was founded 60 years ago.
  Fact 0.3: Warner Bros. Records was founded by James Conkling.
  Fact 0.4: Warner Bros. Records is self-distributed in the US.
  Fact 0.5: Warner Bros. Records is distributed outside the US by WEA International.
  Fact 0.6: Warner Bros. Records re-issues are distributed by Rhino Entertainment Company.
  Fact 0.7: Warner Bros. Records has the genre listed as various.
  Fact 0.8: Warner Bros. Records has country of origin United States.
  Fact 0.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 0.10: Warner Bros. Records has the official website warnerbrosrecords.com.
Sentence 1: "Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
  Fact 1.0: 'Just Got Started Lovin' You' is a song.
  Fact 1.1: 'Just Got Started Lovin' You' was co-written by American country music artist James Otto.
  Fact 1.2: 'Just Got Started Lovin' You' was recorded by American country music artist James Otto.
  Fact 1.3: 'Just Got Started Lovin' You' was released in July 2007.
  Fact 1.4: 'Just Got Started Lovin' You' was released as the first single from the album 'Sunset Man'.
  Fact 1.5: On the Hot Country Songs chart dated May 17, 2008, 'Just Got Started Lovin' You' reached number one.
  Fact 1.6: 'Just Got Started Lovin' You' is James Otto's first number-one hit.
  Fact 1.7: 'Just Got Started Lovin' You' is James Otto's only number-one hit to date.
  Fact 1.8: 'Just Got Started Lovin' You' was the number one song on Billboard's year-end 2008 Hot Country Songs chart.
Sentence 2: Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
  Fact 2.0: Sunset Man is the second studio album from American country music singer James Otto.
  Fact 2.1: Sunset Man was released April 8, 2008.
  Fact 2.2: Sunset Man was released on Warner Bros. Records.
  Fact 2.3: The lead-off single from Sunset Man is 'Just Got Started Lovin' You'.
  Fact 2.4: 'Just Got Started Lovin' You' reached number one on the Billboard Hot Country Songs charts in May 2008.
  Fact 2.5: 'For You' was a single from Sunset Man.
  Fact 2.6: 'These Are the Good Ole Days' was a single from Sunset Man.
  Fact 2.7: 'For You' peaked in the mid-30s.
  Fact 2.8: 'These Are the Good Ole Days' peaked in the mid-30s.
  Fact 2.9: As of May 2010, Sunset Man has sold 389,000 according to Nielsen SoundScan.

Retrieved items:
<item 1>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 1>

<item 2>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 2>

<item 3>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 3>

<item 4>
Just Got Started Lovin' You
"Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single
from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one
hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
</item 4>

<item 5>
Sunset Man
Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just
Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole
Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
</item 5>

<item 6>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 6>

<item 7>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 7>

<item 8>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 8>

<item 9>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 9>

<item 10>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 10>
=== END ITEM id=000345bc5f198e85 ===
