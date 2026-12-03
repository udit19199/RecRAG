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

This file has 5 items.

=== ITEM id=e53f17f457d18b81 ===
Gold sentences and facts:
Sentence 0: Flyin' the Koop is the second solo album by New Orleans drummer Stanton Moore. The album includes funk, rock and jazz. Moore's line-up for "Flyin' the Koop" is in part a combination of musicians with whom he played at a "SuperJam" at Tipitina's during Jazz Fest 2000.
  Fact 0.0: Flyin' the Koop is the second solo album by New Orleans drummer Stanton Moore.
  Fact 0.1: Flyin' the Koop includes funk, rock and jazz.
  Fact 0.2: Moore's line-up for "Flyin' the Koop" is in part a combination of musicians with whom he played at a "SuperJam" at Tipitina's during Jazz Fest 2000.
Sentence 1: III is Stanton Moore's third studio solo album released 2006. As each of Moore's solo albums have had unique character, "III" features keyboardist Robert Walter and guitarist Will Bernard for a 1970s-like soul funk with a "sense of authenticity" as "artists who live it."
  Fact 1.0: III is Stanton Moore's third studio solo album.
  Fact 1.1: III was released in 2006.
  Fact 1.2: Each of Stanton Moore's solo albums has had a unique character.
  Fact 1.3: III features keyboardist Robert Walter.
  Fact 1.4: III features guitarist Will Bernard.
  Fact 1.5: III features a 1970s-like soul funk with a "sense of authenticity" as "artists who live it."
Sentence 2: Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
  Fact 2.0: Brazilians of at least partial African heritage make up a large percentage of the population.
  Fact 2.1: Few blacks have been elected as politicians.
  Fact 2.2: The city of Salvador, Bahia is 80% people of color.
  Fact 2.3: Voters have not elected a mayor of color in Salvador, Bahia.
  Fact 2.4: Journalists say US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement.
  Fact 2.5: The Voting Rights Act of 1965 protected the franchise for minorities.
  Fact 2.6: Blacks in the South regained the power to vote for the first time since the turn of the 20th century.
  Fact 2.7: New Orleans elected its first black mayor in the 1970s.
  Fact 2.8: New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.

Retrieved items:
<item 1>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 1>

<item 2>
Detroit
Beginning with its incorporation in 1802, Detroit has had a total of 74 mayors. Detroit's last mayor from the Republican Party was Louis Miriani, who served
from 1957 to 1962. In 1973, the city elected its first black mayor, Coleman Young. Despite development efforts, his combative style during his five terms in
office was not well received by many suburban residents. Mayor Dennis Archer, a former Michigan Supreme Court Justice, refocused the city's attention on
redevelopment with a plan to permit three casinos downtown. By 2008, three major casino resort hotels established operations in the city.
</item 2>

<item 3>
New York City
The present mayor is Bill de Blasio, the first Democrat since 1993. He was elected in 2013 with over 73% of the vote, and assumed office on January 1, 2014.
</item 3>

<item 4>
2017 Atlantic City mayoral election
The 2017 Atlantic City mayoral election was held on November 7, 2017 to elect the Mayor of Atlantic City, New Jersey. Primary elections were held on June 6.
Incumbent Republican Don Guardian lost re-election to a second term to Democratic city councilman Frank Gilliam.
</item 4>

<item 5>
2016 London mayoral election
This was the first election to not feature either of the two previous holders of the office, Ken Livingstone and Boris Johnson, who had run against each other
in 2008 and 2012. Johnson, as incumbent mayor, had chosen not to stand for re-election for a third term in office, having been elected as the Conservative Party
MP for Uxbridge and South Ruislip at the 2015 general election. The campaign was dominated by the personal battle between Goldsmith and Khan, and their
contrasting class and ethnic backgrounds. Through his victory, Khan became the second Labour Party Mayor of London after Livingstone, and the first Muslim mayor
of a European Union capital city.
</item 5>

<item 6>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 6>

<item 7>
Mayor of Jersey City, New Jersey
The Mayor of the City of Jersey City is the head of the executive branch of government of Jersey City, New Jersey, United States. The mayor has the duty to
enforce the municipal charter and ordinances; prepare the annual budget; appoint deputy mayors, department heads, and aides; and approve or veto ordinances
passed by the City Council. The mayor is popularly elected in a nonpartisan general election. The office is held for a four - year term without term limits,
although the current term is a four - and - a-half - year term, due to a change in election dates.
</item 7>

<item 8>
E. Denise Simmons
E. Denise Simmons is the former mayor of Cambridge, Massachusetts, having served her first mayoral term during the 2008–2009 term and she was the first openly
lesbian African-American mayor in the United States. The previous mayor of Cambridge, Kenneth Reeves, was the first openly gay African-American mayor in the
United States. As Cambridge mayor, Simmons served as head of the city's legislative body—while the non-elected city manager serves as the city's chief executive
officer.
</item 8>

<item 9>
African Americans in the United States Congress
As a result of these measures, blacks acquired the right to vote across the Southern states. In several states (notably Mississippi and South Carolina), blacks
were the majority of the population. By forming coalitions with pro-Union whites, Republicans took control of the state legislatures. At the time, state
legislatures elected the members of the US Senate. During Reconstruction, only the state legislature of Mississippi elected any black senators. On February 25,
1870, Hiram Rhodes Revels was seated as the first black member of the Senate, while Blanche Bruce, also of Mississippi, seated in 1875, was the second. Revels
was the first black member of the Congress overall.
</item 9>

<item 10>
African-American candidates for President of the United States
Major party, African American candidates for President of the United States could not run in primaries until nearly the third quarter of the 20th century, after
the passage of the Civil Rights Act (1964) and Voting Rights Act (1965) opened up political participation to blacks in the South. Also, party changes to give
more weight to candidates' performance in primaries, rather than to party leaders' negotiation in secret, opened up the fields. In 2008, Senator Barack Obama
was elected the 44th president of the United States, the first African American to win the office.
</item 10>
=== END ITEM id=e53f17f457d18b81 ===

=== ITEM id=8bd21b146ff9a7c7 ===
Gold sentences and facts:
Sentence 0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 0.0: Pulaski High School is a public high school in Pulaski, Wisconsin.
  Fact 0.1: Pulaski High School is in Brown County, Wisconsin.
  Fact 0.2: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 0.3: Pulaski High School serves students in grades 9 through 12.
  Fact 0.4: Pulaski High School's mascot is the Red Raider.
Sentence 1: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 1.0: Quinn was born in Green Bay, Wisconsin.
  Fact 1.1: Quinn was a realtor.
  Fact 1.2: Quinn served on the Green Bay Common Council.
  Fact 1.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 1.4: Quinn served on the local Board of Education.
  Fact 1.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 1.6: Quinn was a Republican.
Sentence 2: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 2.0: John C. Petersen lived from November 2, 1842 to July 10, 1887.
  Fact 2.1: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 2.2: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 2.3: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 2.4: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 2.5: John C. Petersen was opposed in his re-election by a Democrat.
Sentence 3: WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated Shirley in the Town of Glenmore in southeastern Brown County.
  Fact 3.0: WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin.
  Fact 3.1: WAPL serves the Green Bay and Appleton-Oshkosh areas.
  Fact 3.2: WAPL is owned by Woodward Communications.
  Fact 3.3: WAPL has studios on College Avenue in Appleton.
  Fact 3.4: WAPL has transmitting facilities located near the WGBA Tower west of unincorporated Shirley.
  Fact 3.5: The WGBA Tower is in the Town of Glenmore in southeastern Brown County.

Retrieved items:
<item 1>
WEVS
WEVS (88.3 FM) is a radio station licensed to Nashua, New Hampshire and serving the southern part of the Manchester market. The station is owned by New
Hampshire Public Radio, and is an affiliate of their public radio network .
</item 1>

<item 2>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 2>

<item 3>
WRLS-FM
WRLS-FM (92.3 FM) is a radio station licensed to serve the community of Hayward, Wisconsin, United States. The station's broadcast license is held by
Vacationland Broadcasting, Inc.
</item 3>

<item 4>
KAPE
KAPE (1550 AM, "Cape Radio 1550") is an American radio station licensed to serve the community of Cape Girardeau, Missouri. The station is owned by Withers
Broadcasting and the broadcast license is held by Withers Broadcasting Company of Missouri, LLC.
</item 4>

<item 5>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 5>

<item 6>
WZRO-LP
WZRO-LP (93.1 FM) was a radio station formerly licensed to Suwannee, Florida, United States. The station was owned by Suwannee River Fishing Association.
</item 6>

<item 7>
WGFX
WGFX is a radio station broadcasting on the FM band at 104.5 MHz licensed to the city of Gallatin, Tennessee, but serving the Nashville market as a whole. It is
currently branded as 104.5 The Zone, broadcasting a sports talk format. It is owned by Cumulus Media and operates out of studios in Nashville's Music Row
district. Its transmitter is located just north of downtown Nashville.
</item 7>

<item 8>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 8>

<item 9>
WAJI
WAJI (95.1 FM) is a radio station broadcasting an adult contemporary format. Licensed to Fort Wayne, Indiana, United States, the station is currently owned by
Sarkes Tarzian, Inc.
</item 9>

<item 10>
WFMK
WFMK (99.1 FM) is an adult contemporary radio station licensed to East Lansing, Michigan and serving the Lansing radio market. The station is owned by
Townsquare Media and broadcasts in HD radio.
</item 10>

<item 11>
WHOS
WHOS (800 AM, "The Big Talker") is a radio station licensed to serve Decatur, Alabama, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Capstar TX Limited Partnership. WHOS is one of five stations in the Huntsville, Alabama, market owned by iHeartMedia, Inc.. The
station is also simulcast on WBHP at 1230 AM in Huntsville, a 106.5 FM broadcast translator in Huntsville, and on WQRV-HD2 (HD Radio). Its studios are located
in Madison, Alabama and its transmitter is located in West Decatur, Alabama.
</item 11>

<item 12>
WRNX
WRNX (100.9 FM) is an American radio station licensed to serve the community of Amherst, Massachusetts. The station is owned by iHeartMedia and the broadcast
license is held by CC Licenses, LLC.
</item 12>

<item 13>
WMEZ
WMEZ is a soft rock radio station in the Pensacola, Florida, market owned by Cumulus Media Inc. through licensee Cumulus Licensing LLC. It broadcasts an adult
contemporary format using the name "Today's Soft Rock 94.1" on FM frequency 94.1 MHz. Its studios are in Pensacola and its transmitter is near Robertsdale,
Alabama.
</item 13>

<item 14>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 14>

<item 15>
WNAM
WNAM (1280 AM) is an adult standards formatted radio station licensed to Neenah-Menasha, Wisconsin, that serves the Appleton-Oshkosh area. The station is owned
by Cumulus Media. It uses the "America's Best Music" format supplied by co-owned Westwood One, that combines soft oldies and soft adult contemporary music with
a few standards songs each hour.
</item 15>

<item 16>
WIKK
WIKK (103.5 FM, "The Eagle") is a radio station broadcasting a classic rock format and licensed to serve the community of Newton, Illinois, United States. The
station is currently owned by Forcht Broadcasting and features programming from Westwood One.
</item 16>

<item 17>
WCCO-TV
WCCO-TV, virtual channel 4 (UHF digital channel 32), is a CBS owned-and-operated television station, licensed to Minneapolis, Minnesota, United States and
serving the Twin Cities television market. The station is owned by the CBS Television Stations subsidiary of CBS Corporation. WCCO-TV's studios are located on
South 11th Street along Nicollet Mall in downtown Minneapolis, and its transmitter is located at the Telefarm complex in Shoreview, Minnesota.
</item 17>

<item 18>
WRVF
WRVF (101.5 FM, "101.5 The River") is an American adult contemporary music formatted radio station in Toledo, Ohio, owned by iHeartMedia, Inc. (formerly Clear
Channel Communications). The station boasts a signal that covers most of northwestern Ohio and southeastern Michigan and can be heard well in parts of the
Detroit area. The station is audible as far north as Sterling Heights, Michigan, as far east as Sandusky, Ohio, westward almost to the Indiana state line, and
almost as far south as Lima, Ohio. The 101.5 frequency has featured some form of soft music format for decades, evolving from easy listening into mainstream AC.
</item 18>

<item 19>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 19>

<item 20>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 20>

<item 21>
WMMW
WMMW (1470 AM) is a radio station licensed to Meriden, Connecticut. broadcasting a talk radio format. WMMW is part of a three station simulcast, along with 610
WSNG, Torrington and the home base, 1360 WDRC (AM), Hartford. The three stations use the slogan "The Talk of Connecticut" featuring a local morning show and
syndicated programs the rest of the day, including Michael Savage. The station is owned by Red Wolf Broadcasting and features programming from Fox News Radio,
Talk Radio Network and Westwood One. The station provides a blend of issue-oriented talk, news and information.
</item 21>

<item 22>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 22>

<item 23>
WADK
WADK (1540 AM) is a radio station licensed to serve Newport, Rhode Island. The station is owned by 3G Broadcasting, Inc. It airs a News/Talk format, with Jazz
airing each weekend and local high school football and Salve Regina University college football home games during the autumn.
</item 23>

<item 24>
WUSH
WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia, serving Hampton Roads. WUSH is owned and operated by Sinclair
Telecable, Inc.
</item 24>

<item 25>
WOLR
WOLR (91.3 FM) is a Christian contemporary music formatted radio station licensed to serve the community of Lake City, Florida, United States. The station's
broadcast license is held by Faith Radio Network, Inc.
</item 25>

<item 26>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 26>

<item 27>
WAGF-FM
WAGF-FM (101.3 FM, "101.3 The Touch") is a radio station broadcasting an Urban Adult Contemporary music format. Licensed to Dothan, Alabama, United States, the
station is currently owned by Wilson Broadcasting Co., Inc.
</item 27>

<item 28>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 28>

<item 29>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 29>

<item 30>
WGSX
WGSX (104.3 FM) is a radio station licensed to Lynn Haven, Florida, United States. The station serves the Panama City area. The station is owned by Horizon
Broadcasting Company, Inc.
</item 30>

<item 31>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 31>

<item 32>
WJLU
WJLU is a Christian radio station broadcasting on 89.7 FM, licensed to New Smyrna Beach, Florida, and serving Daytona Beach, Florida, New Smyrna Beach, Florida,
and Deltona, Florida. The station's format consists of Christian contemporary music and Christian talk and teaching. WJLU's programming is also heard on sister
station WJLH 90.3 in Flagler Beach, Florida, and is heard locally on translators in Daytona Beach, Florida, DeLand, Florida, and Deltona, Florida. The station
began broadcasting on October 7, 1989, and had an ERP of 1,000 watts at 200 feet.
</item 32>

<item 33>
WHVW
WHVW (950 AM) is a radio station licensed to Hyde Park, New York that is noted for its eclectic format based on old-fashioned blues, jazz, country and Americana
music. In a time of corporate ownership of broadcast outlets, it is also one of only three Hudson Valley radio stations that are independently owned - the other
two being WTBQ in Warwick and WDST in Woodstock. WHVW broadcasts on 950 kHz with a power of 500 watts daytime and 57 watts nighttime from a tower located off
Route 9G in the Town of Hyde Park. Its studios are located at 316 Main Street in Poughkeepsie, New York.
</item 33>

<item 34>
WWPT
WWPT (90.3 FM, "Wrecker Radio") is a high school radio station licensed to serve Westport, Connecticut. The station is owned by Staples High School and licensed
to the Westport Board of Education. It airs a high school radio format.
</item 34>

<item 35>
College Place, Washington
College Place is a city in Walla Walla County, Washington, United States next to Walla Walla, Washington. The population was 8,765 at the time of the 2010
census.
</item 35>

<item 36>
WXKC
WXKC (99.9 FM, "Classy 100") is a radio station in Erie, Pennsylvania. It plays adult contemporary music and is owned by Cumulus Media.
</item 36>

<item 37>
WRGV
WRGV (107.3 FM) is a radio station licensed to serve the community of Pensacola, Florida, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Clear Channel Broadcasting Licenses, Inc. WRGV broadcasts an urban contemporary music format to the greater Pensacola, Florida,
and Mobile, Alabama, area. Its studios are located located inside the building of unrelated television station WKRG on Broadcast Drive in Mobile, and the
transmitter is near Robertsdale, Alabama.
</item 37>

<item 38>
WFBG
WFBG (1290 AM) is a news/talk radio station broadcasting in Altoona, Pennsylvania. WFBG originally broadcast on the frequency of 1310 kilohertz and was known as
"The Voice of the Alleghenies".
</item 38>

<item 39>
WXBX
WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX
is owned and operated by Three Rivers Media Corporation.
</item 39>

<item 40>
WGLF
WGLF (104.1 FM) is a classic hits radio station in the Tallahassee, Florida, market owned by Cumulus Licensing LLC. Its studios are located in the westside of
Tallahassee and its transmitter is based east of the city near Lloyd, Florida.
</item 40>

<item 41>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 41>

<item 42>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 42>

<item 43>
WJTQ
WJTQ (100.7 FM) is an American commercial radio station serving the Pensacola, Florida, and Mobile, Alabama markets. The station, established in 1965, is owned
by Cumulus Media and its broadcast license is held by Cumulus Licensing, LLC. Its studios are in Pensacola and its transmitter is near Robertsdale, Alabama.
</item 43>

<item 44>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 44>

<item 45>
WHRZ-LP
WHRZ-LP (104.1 FM) also known as The Z, is a non-commercial low-power FM radio station located in Spartanburg, South Carolina. The station is licensed by the
FCC to broadcast with an ERP of 47 watts (.047 kW).
</item 45>

<item 46>
KPBD
KPBD (89.3 FM) is a defunct American non-commercial educational radio station that was licensed to serve the community of Big Spring, the county seat of Howard
County, Texas. The station's broadcast license was held by Paulino Bernal Evangelism. The station began broadcasting in June 2005 and went dark in May 2009
which led to the cancellation of the station's broadcast license in June 2011.
</item 46>

<item 47>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 47>

<item 48>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 48>

<item 49>
WRMN
WRMN (1410 AM) is an American radio station licensed to serve the community of Elgin, Illinois. The station's broadcast license is held by Elgin Community
Broadcasting LLC.
</item 49>

<item 50>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 50>
=== END ITEM id=8bd21b146ff9a7c7 ===

=== ITEM id=aeba5225879d4d89 ===
Gold sentences and facts:
Sentence 0: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
  Fact 0.0: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover.
  Fact 0.1: Lots More Blues, Rags and Hollers was released in 1964.
Sentence 1: In the Treaty of Paris after the Revolution, the British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States, without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there. Because many of the tribes had fought as allies of the British, the United States compelled tribal leaders to sign away lands in postwar treaties, and began dividing these lands for settlement. This provoked a war in the Northwest Territory in which the U.S. forces performed poorly; the Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at the hands of American Indians. President Washington dispatched a newly trained army to the region, which decisively defeated the Indian confederacy at the Battle of Fallen Timbers in 1794.
  Fact 1.0: In the Treaty of Paris after the Revolution, the British ceded the lands between the Appalachian Mountains and the Mississippi River to the United States.
  Fact 1.1: The British ceded those lands without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there.
  Fact 1.2: Many of the tribes had fought as allies of the British.
  Fact 1.3: The United States compelled tribal leaders to sign away lands in postwar treaties.
  Fact 1.4: The United States began dividing these lands for settlement.
  Fact 1.5: This provoked a war in the Northwest Territory in which the U.S. forces performed poorly.
  Fact 1.6: The Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at the hands of American Indians.
  Fact 1.7: President Washington dispatched a newly trained army to the region.
  Fact 1.8: The newly trained army decisively defeated the Indian confederacy at the Battle of Fallen Timbers in 1794.
Sentence 2: Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
  Fact 2.0: Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota.
  Fact 2.1: John 'Spider' Koerner played guitar and vocals in Koerner, Ray & Glover.
  Fact 2.2: Dave 'Snaker' Ray played guitar and vocals in Koerner, Ray & Glover.
  Fact 2.3: Tony 'Little Sun' Glover played harmonica in Koerner, Ray & Glover.
  Fact 2.4: Koerner, Ray & Glover were notable figures of the revival of folk music and blues in the 1960s.
Sentence 3: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 3.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 3.1: Minneapolis lies just north of the river's confluence with the Minnesota River.
  Fact 3.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 3.3: Minneapolis is abundantly rich in water.
  Fact 3.4: Minneapolis has 13 lakes.
  Fact 3.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 3.6: Minneapolis's lakes are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 3.7: Minneapolis was once the world's flour milling capital.
  Fact 3.8: Minneapolis was a hub for timber.
  Fact 3.9: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 3.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 3.11: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 3.12: Minneapolis is an integral link to the global economy.
  Fact 3.13: Minneapolis is categorized as a global city.

Retrieved items:
<item 1>
Mexican Cession
The Mexican Cession of 1848 is a historical name in the United States for the region of the modern day southwestern United States that Mexico ceded to the U.S.
in the Treaty of Guadalupe Hidalgo in 1848. It had not been part of the areas east of the Rio Grande which had been claimed by the Republic of Texas, though the
Texas annexation resolution two years earlier had not specified the southern and western boundary of Texas. The Mexican Cession (529,000 sq. miles) was the
third largest acquisition of territory in US history. The largest was the Louisiana Purchase, with some 827,000 sq. miles, followed by the acquisition of Alaska
(about 586,000 sq. miles).
</item 1>

<item 2>
Lots More Blues, Rags and Hollers
Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
</item 2>

<item 3>
French and Indian War
The outcome was one of the most significant developments in a century of Anglo - French conflict. France ceded to Great Britain its territory east of the
Mississippi. It ceded French Louisiana west of the Mississippi River (including New Orleans) to its ally Spain in compensation for Spain's loss to Britain of
Florida. (Spain had ceded Florida to Britain in exchange for the return of Havana, Cuba.) France's colonial presence north of the Caribbean was reduced to the
islands of Saint Pierre and Miquelon, confirming Great Britain's position as the dominant colonial power in eastern North America.
</item 3>

<item 4>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 4>

<item 5>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 5>

<item 6>
American Indian Wars
When the British made peace with the Americans in the Treaty of Paris (1783), they ceded a vast amount of Native American territory (without the consent of the
indigenous peoples) to the United States. The United States treated the Native Americans who had fought with the British as enemy allies, a conquered people who
had lost their land. The federal government of the United States was eager to expand, and the national government did so by purchasing Native American land in
treaties and through warfare.
</item 6>

<item 7>
Two Mile Square Reservation
The Two Mile Square Reservation or Two Mile Square Reserve was a tract of land in Ohio ceded by Native Americans to the United States of America in the Treaty
of Greenville in 1795. It was subsequently surveyed in a manner different from surrounding land, and lots sold to settlers.
</item 7>

<item 8>
Louisiana Purchase
In 1798, Spain revoked the treaty allowing American use of New Orleans, greatly upsetting Americans. In 1801, Spanish Governor Don Juan Manuel de Salcedo took
over from the Marquess of Casa Calvo, and restored the American right to deposit goods. However, in 1800 Spain had ceded the Louisiana territory back to France
as part of Napoleon's secret Third Treaty of San Ildefonso. The territory nominally remained under Spanish control, until a transfer of power to France on 30
November 1803, just three weeks before the formal cession of the territory to the United States on 20 December 1803. A further ceremony was held in St. Louis a
few months later partially due to winter conditions impeding the arrival of news, Upper Louisiana, regarding the New Orleans formalities. The 9 -- 10 March 1804
event is remembered as Three Flags Day.
</item 8>

<item 9>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 9>

<item 10>
Military history of the United States
In the Treaty of Paris after the Revolution, the British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States,
without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there. Because many of the tribes had fought as allies of the British, the
United States compelled tribal leaders to sign away lands in postwar treaties, and began dividing these lands for settlement. This provoked a war in the
Northwest Territory in which the U.S. forces performed poorly; the Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at
the hands of American Indians. President Washington dispatched a newly trained army to the region, which decisively defeated the Indian confederacy at the
Battle of Fallen Timbers in 1794.
</item 10>
=== END ITEM id=aeba5225879d4d89 ===

=== ITEM id=4fa07f5c73a295cf ===
Gold sentences and facts:
Sentence 0: Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was 1,890 at the 2010 census, up from 1,372 at the 2000 census.
  Fact 0.0: Los Alamos means "The Cottonwoods" in Spanish
  Fact 0.1: Los Alamos is a census-designated place (CDP)
  Fact 0.2: Los Alamos is in Santa Barbara County, California, United States
  Fact 0.3: Los Alamos is located in the Los Alamos Valley
  Fact 0.4: The town of Los Alamos is usually considered part of the Santa Ynez Valley community
  Fact 0.5: Los Alamos is connected to the cities Vandenberg AFB, Lompoc, Buellton, and Solvang
  Fact 0.6: Los Alamos is connected to other Santa Barbara County cities
  Fact 0.7: Los Alamos is northwest of Los Angeles
  Fact 0.8: Los Alamos is south of San Francisco
  Fact 0.9: The population of Los Alamos was 1,890 at the 2010 census
  Fact 0.10: The population of Los Alamos increased from 1,372 at the 2000 census
Sentence 1: KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and the transmitter tower is located west of Los Alamos, New Mexico.
  Fact 1.0: KABG broadcasts at 98.5 MHz
  Fact 1.1: KABG is an American radio station
  Fact 1.2: KABG is licensed to Los Alamos, New Mexico
  Fact 1.3: KABG serves the Santa Fe and Albuquerque radio markets
  Fact 1.4: KABG is owned by American General Media
  Fact 1.5: KABG has a classic hits format
  Fact 1.6: KABG plays top 40 hits mostly from the 1970s to the early 1990s
  Fact 1.7: KABG's studios are located in Northeast Albuquerque
  Fact 1.8: KABG's transmitter tower is located west of Los Alamos, New Mexico

Retrieved items:
<item 1>
Alamo, Tennessee
Alamo is a town in Crockett County, Tennessee. Its population was 2,461 at the time of the 2010 U.S. Census. Alamo, for historical reasons, is the county seat
of Crockett County (see Davy Crockett and the Alamo). Alamo is located in the central part of West Tennessee, about 30 miles from the Mississippi River.
</item 1>

<item 2>
Isotopes Park
Isotopes Park is a minor league baseball stadium located in Albuquerque, New Mexico and is the home field of the Albuquerque Isotopes of the Pacific Coast
League, the Triple-A affiliate of the Colorado Rockies. The facility was also previously used by the baseball program of the University of New Mexico. The
stadium also hosts New Mexico United, an expansion team in the United Soccer League that began play in 2019.
</item 2>

<item 3>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 3>

<item 4>
KLAG
KLAG (91.7 FM) is a radio station licensed to serve Alamogordo, New Mexico. The station is owned by Educational Media Foundation. It airs an adult contemporary
Christian music format.
</item 4>

<item 5>
Antelope Wells, New Mexico
Antelope Wells is a small unincorporated community in Hidalgo County, New Mexico, United States. The community is located along the Mexico – United States
border, in the New Mexico Bootheel region, located across the border from the small settlement of El Berrendo, Chihuahua, Mexico. Despite its name, there are
neither antelope nor wells in the area. The name comes from an old ranch, located north of the current community. The only inhabitants of the community are
United States Customs and Border Protection employees.
</item 5>

<item 6>
Elephant Butte, New Mexico
Elephant Butte is a city in Sierra County, New Mexico, United States, near Elephant Butte Reservoir and State Park. The population was 1,390 at the 2000 census.
</item 6>

<item 7>
Las Cruces, New Mexico
Las Cruces, also known as ``The City of the Crosses '', is the seat of Doña Ana County, New Mexico, United States. As of the 2010 census the population was
97,618, and in 2015 the estimated population was 101,643, making it the second largest city in the state, after Albuquerque. Las Cruces is the largest city in
both Doña Ana County and southern New Mexico. The Las Cruces metropolitan area had an estimated population of 213,676 in 2014. It is the principal city of a
metropolitan statistical area which encompasses all of Doña Ana County and is part of the larger El Paso -- Las Cruces combined statistical area.
</item 7>

<item 8>
Bissegem
Bissegem is a sub-municipality of the city of Kortrijk, Belgium. It is part of the urban area of this city. As of 2007 it had a population of 15,533.
</item 8>

<item 9>
KAGH-FM
KAGH-FM (104.9 FM, "Today's Country 104.9") is a radio station licensed to serve Crossett, Arkansas, United States. The station is owned by Crossett Radio and
licensed to Peggy S. Medlin's Ashley County Broadcasters, Inc.
</item 9>

<item 10>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 10>
=== END ITEM id=4fa07f5c73a295cf ===

=== ITEM id=e0ea84807c5960c6 ===
Gold sentences and facts:
Sentence 0: Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the "Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane (เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
  Fact 0.0: Chao Phraya Bodindecha lived from 1777 to 1849
  Fact 0.1: Chao Phraya Bodindecha's personal name was Sing Sinhaseni
  Fact 0.2: Chao Phraya Bodindecha was one of the most prominent political and military figures of the early Bangkok Rattanakosin Kingdom
  Fact 0.3: Bodindecha was a top military general
  Fact 0.4: Bodindecha was Chief Minister in charge of civilian affairs as the 'Akkhra Maha Senabodi' of the 'Samuha Nayok'
  Fact 0.5: Bodindecha held these civilian and military posts during the reign of King Rama III
  Fact 0.6: Bodindecha was known for putting down the Laotian Rebellion (1826–1828) of Lord Anouvong of Vientiane
  Fact 0.7: Bodindecha campaigned during the Siamese-Vietnamese Wars of 1831–1834
  Fact 0.8: Bodindecha campaigned during the Siamese-Vietnamese Wars of 1841–1845
Sentence 1: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 1.0: Bang Bon is one of the 50 districts (khet) of Bangkok, Thailand
  Fact 1.1: Bang Bon's neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok
  Fact 1.2: Bang Bon's neighbours include Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province
  Fact 1.3: Bang Bon's neighbours include Nong Khaem District of Bangkok
Sentence 2: Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
  Fact 2.0: Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh
  Fact 2.1: The bulldozing and landscaping was done to make the beach more 'paradise-like'
  Fact 2.2: The production altered some sand dunes on the beach
  Fact 2.3: The production cleared some coconut trees and grass to widen the beach
  Fact 2.4: Fox set aside a fund to reconstruct and return the beach to its natural state
  Fact 2.5: Lawsuits were filed by environmentalists
  Fact 2.6: The environmentalists who filed lawsuits believed the ecosystem damage was permanent
  Fact 2.7: The environmentalists who filed lawsuits believed restoration attempts had failed
  Fact 2.8: After shooting, a clear flat area was left at one end of the beach, created artificially with an odd layout of trees
  Fact 2.9: The artificial flat area was never rectified
  Fact 2.10: The entire area remained damaged from its original state until the tsunami of 2004

Retrieved items:
<item 1>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 1>

<item 2>
Woodland Beach, Delaware
Woodland Beach is an unincorporated community in Kent County, Delaware, United States. Woodland Beach is along the Delaware Bay east of Smyrna at the eastern
terminus of Delaware Route 6. The Woodland Beach Wildlife Area is located in Woodland Beach.
</item 2>

<item 3>
Bethania, Queensland
Bethania is a suburb of Logan City, Queensland, Australia. It is situated on the main Beenleigh railway line and lies south of the Logan River. The lower lying
areas near the river occasionally suffer floods.
</item 3>

<item 4>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 4>

<item 5>
Bakke Mountain
Bakke Mountain is a summit located in the town of Florida, Massachusetts. It was named for Master Sergeant Roald Bakke, who died in the collapse of Texas Tower
4. The mountain is the scene of wildlife and forest conservation efforts and serves as one of the primary sites of the Hoosac Wind Project. The Bakke Mountain
Wind Farm is a proposed alternative energy wind plant located on the mountain.
</item 5>

<item 6>
Whihala Beach County Park
Whihala Beach County Park is a park in Whiting, Indiana, United States, located at 1561 Park Rd. It is a public beach with available life guards. The beach was
previously named Whiting Beach.
</item 6>

<item 7>
Woman on the Beach
Woman on the Beach is the seventh feature film by South Korean director Hong Sang-soo, and was released in 2006.
</item 7>

<item 8>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 8>

<item 9>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 9>

<item 10>
Mike and Dave Need Wedding Dates
Principal photography began on May 25, 2015, and lasted through August 13, 2015. On June 2, the main cast began filming in Oahu, Hawaii. On June 3, Efron was
spotted filming. On June 11, Kendrick was spotted filming. On June 12, Efron and DeVine were filming on a Hawaiian beach. On June 15, Efron was on set with
DeVine. On June 16, more filming occurred involving the film's main characters.
</item 10>

<item 11>
Marichjhanpi
Marichjhanpi is an island set in the mangrove forests of the Sundarbans in West Bengal, India. It is mostly remembered today for the incident in 1979 when the
newly elected Communist Party of India (Marxist) government of West Bengal forcibly evicted thousands of Bengali refugees who had settled on the island. The
government's actions resulted in the deaths of many refugees; although the exact number is unknown, researchers believe that at least several hundred people
died from police brutality, disease and starvation. The Marichjhanpi massacre forms the backdrop of Amitav Ghosh's novel, "The Hungry Tide."
</item 11>

<item 12>
Tallebudgera Creek Dam
The Tallebudgera Creek Dam, or colloquially Tally Dam, is a decommissioned embankment dam across the upper reaches of the Tallebudgera Creek, located in the
South East region of Queensland, Australia. The initial purpose of the dam from its establishment until its decommissioning during the 1970s was for the supply
of potable water to the Gold Coast region. There is no public access to the dam.
</item 12>

<item 13>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 13>

<item 14>
Ramananda College
Ramananda College is an institution of higher education situated at Bishnupur, Bankura district, in the state of West Bengal, India. It is the only
co-educational degree college at the headquarters of Bishnupur subdivision.
</item 14>

<item 15>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 15>

<item 16>
Sundance Beach
Sundance Beach is a summer village in Alberta, Canada. It is located on the northern shore of Pigeon Lake. Mission Beach is a locality within the summer
village.
</item 16>

<item 17>
Planet of the Apes (1968 film)
Filming began on May 21, 1967, and ended on August 10, 1967. Most of the early scenes of a desert - like terrain were shot in northern Arizona near the Grand
Canyon, the Colorado River, Lake Powell, Glen Canyon and other locations near Page, Arizona Most scenes of the ape village, interiors and exteriors, were filmed
on the Fox Ranch in Malibu Creek State Park, northwest of Los Angeles, essentially the backlot of 20th Century Fox. The concluding beach scenes were filmed on a
stretch of California seacoast between Malibu and Oxnard with cliffs that towered 130 feet above the shore. Reaching the beach on foot was virtually impossible,
so cast, crew, film equipment, and even horses had to be lowered in by helicopter. The home movies of Roddy McDowall (on YouTube) show makeup, the Ape Village
set and the beach site / set - a wooden ramp was built around the point from Westward Beach to Pirates Cove for access to the beach set.
</item 17>

<item 18>
Fatal Bond
Fatal Bond is a 1991 Australian erotic thriller film, directed by Vince Monton, starring Linda Blair and Jerome Ehlers. It was filmed in the Northern Beaches
area of Sydney, Australia, including Narrabeen Caravan Park.
</item 18>

<item 19>
Sylvan Beach Union Chapel
Sylvan Beach Union Chapel is a historic interdenominational church building located at Sylvan Beach in Oneida County, New York. It opened on July 3, 1887 and
worship services have been held there every summer since then. The film "The Sterile Cuckoo" starring Liza Minnelli was shot in part at the church.
</item 19>

<item 20>
Dhanushkodi Tirtham
Dhanushkodi Tirtham is one of the Tirthas in the island of Rameswaram, Tamil Nadu, India. This is located beside the ghost town of Dhanushkodi at the
easternmost tip of Rameswaram Island. Rama used his bow's (Dhanush) end (Kodi) to break the bridge - Adam's Bridge (hence the name). This bridge was used for
his army to cross over to Lanka for the victorious war against Ravana.
</item 20>

<item 21>
Bodil Udsen
She was a student at the Rysensteen Gymnasium in Copenhagen in 1944 and entered film in 1955. She also worked extensively in Danish theatre and appeared in the
Danish TV series Huset på Christianshavn as Emma from 1970 to 1977.
</item 21>

<item 22>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 22>

<item 23>
The Beach (film)
Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it
more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to
reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent
and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an
odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
</item 23>

<item 24>
Mortu Nega
Mortu Nega (English: "Death Denied" or "Those Whom Death Refused") is a 1988 historic film by Flora Gomes, a director from Guinea-Bissau. "Mortu Nega" was
Gomes' first feature-length film. This is the first docufiction, more precisely the first ethnofiction, from his country that shows, in an expressive and
touching way, the experiences of the Guinea-Bissau War of Independence. This film blends contemporary history with mythology, in this case African mythology.
"Mortu Nega" was the first film produced in independent Guinea-Bissau. Its world premiere was at the Venice Film Festival on August 29, 1988.
</item 24>

<item 25>
Beach Spike
Beach Spike ("Yit long kau oi jin" 熱浪球愛戰) is a 2011 Hong Kong film directed by Tony Tang. The film involves a female beach volleyball teams with martial arts
skills. It has a proposed cast of veteran actors Bolo Yeung and Ronald Cheng along with the female leads of Theresa Fu, Chrissie Chau, Phoenix Chou and Ankie
Beilke.
</item 25>

<item 26>
Sabaka
Sabaka is a 1954 American adventure film written, directed and co-produced by Frank Ferrin that was shot on location in India. Ferrin also produced and directed
the television show "Andy's Gang" where Nino Marcel as Gunga Ram's series of Indian adventures appeared on the show. The film was originally released as The
Hindu in 1953.
</item 26>

<item 27>
Budge Budge College
Budge Budge College, established in 1971, is an undergraduate college in Budge Budge, West Bengal, India. It is affiliated with the University of Calcutta.
</item 27>

<item 28>
Ban Hinlat
Ban Hinlat is a fishing village in Mounlapamok District, Champasak Province, in southern Laos. It is located near the border with Cambodia.
</item 28>

<item 29>
Beach City, Ohio
Beach City is a village in Stark County, Ohio, United States. The population was 1,033 at the 2010 census. It is part of the Canton-Massillon, OH Metropolitan
Statistical Area.
</item 29>

<item 30>
Ex on the Beach (British TV series)
The seventh series of the show began on 20 June 2017. This series was filmed on location on the island of Bali in Indonesia. The series was confirmed on 26
February 2017. The cast members for the series were confirmed on 23 May 2017 which include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island
contestants Max Morley and Josh Ritchie, as well as Beauty School Cop Outs cast member Savannah Kemplay. Marty and Josh had previously appeared in the third and
sixth series of the show respectively.
</item 30>

<item 31>
Planet of the Apes (1968 film)
The remains of the Statue of Liberty were shot in a secluded cove on the far eastern end of Westward Beach, between Zuma Beach and Point Dume in Malibu. As
noted in the documentary Behind the Planet of the Apes, the special effect shot of the half - buried statue was achieved by seamlessly blending a matte painting
with existing cliffs. The shot looking down at Taylor was done from a 70 - foot scaffold, angled over a 1 / 2 - scale papier - mache model of the Statue. The
actors in Planet of the Apes were so affected by their roles and wardrobe that, when not shooting, they automatically segregated themselves with the species
they were portraying.
</item 31>

<item 32>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 32>

<item 33>
Love and Death in a Hot Country
A Hot Country (published as Love and Death in a Hot Country in the US) was the last novel to be written by Shiva Naipaul and also his shortest in length. It was
published in 1983.
</item 33>

<item 34>
Sunset Beach, Oregon
Sunset Beach is a small unincorporated community located between the cities of Seaside and Warrenton in Clatsop County, Oregon, United States. Sunset Beach is
located between U.S. Route 101, Neacoxie Lake and the Pacific Ocean. It serves as the northernmost access to the resort community of Surf Pines, and provides
motor vehicle beach access. The "Fort to Sea Trail", which follows the route used by the Lewis and Clark Expedition when hiking from Fort Clatsop to the Pacific
Ocean, ends at the beach access. A beach of the same name is west of the community.
</item 34>

<item 35>
The Patriot (2000 film)
The film was shot entirely on location in South Carolina, including Charleston, Rock Hill -- for many of the battle scenes, and Lowrys -- for the farm of
Benjamin Martin, as well as nearby Fort Lawn. Other scenes were filmed at Mansfield Plantation, an antebellum rice plantation in Georgetown, Middleton Place in
Charleston, South Carolina, at the Cistern Yard on the campus of College of Charleston, and Hightower Hall and Homestead House at Brattonsville, South Carolina,
along with the grounds of the Brattonsville Plantation in McConnells, South Carolina. Producer Mark Gordon said the production team ``tried their best to be as
authentic as possible ''because`` the backdrop was serious history,'' giving attention to details in period dress. Producer Dean Devlin and the film's costume
designers examined actual Revolutionary War uniforms at the Smithsonian Institution prior to shooting.
</item 35>

<item 36>
Kuramo Beach
Kuramo Beach is a sandy beach in Lagos, Nigeria, located at the south side of Victoria Island, just east of Bar Beach and south of the Kuramo Waters lagoon. It
was the location of numerous illegal shanties and cabins, some of them being used for music entertainment, bars and prostitution. In August 2012, a surge of the
Atlantic Ocean hit Kuramo Beach, destroying some of these shacks and killing 16 people. The next day government authorities evacuated the area, demolished the
remaining shacks and began to refill the sand.
</item 36>

<item 37>
Blue Hawaii
Presley arrived in Hawaii on March 18, 1961, to prepare for a charity concert that he was performing on March 25 to raise funds for the Arizona Memorial at
Pearl Harbor. He arrived at the recording studio on March 21 to start the recording of the film's soundtrack. Three weeks later, location filming had finished,
including scenes at Waikiki Beach, Diamond Head, Mount Tantalus, and Hanauma Bay, a volcanic crater that is open to the sea, near the bedroom community of
Hawaii Kai, a few miles away from Waikiki. Following location filming, the crew returned to the Paramount lot to finish other scenes for the film. Presley would
relax during filming by giving karate demonstrations with his friend and employee, Red West, which resulted in Presley's fingers becoming bruised and swollen.
Wallis warned the female stars of the film to avoid parties hosted by Presley because they were turning up for shooting looking tired.
</item 37>

<item 38>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 38>

<item 39>
The Choice (2016 film)
Principal photography on the film began on October 13, 2014, in Wilmington, North Carolina, and lasted through November 21. For the first three days, the crew
and extras filmed at the Dockside Restaurant & Bar and Bridge Tender Marina along with actors, near Wrightsville Beach. On October 20, filming was taking place
at Hanover Seaside Club in Wrightsville Beach. The production later moved to downtown Wilmington, where filming took place in a house.
</item 39>

<item 40>
Hanthane Kathawa
Hanthane Kathawa (Sinhalese language word means "Story of Hanthana") is a 1969 film based on a love story of university students of Sri Lanka. It was directed
by famous Sri Lankan film director Sugathapala Senerath Yapa and screened on August 1, 1968. This film also remarks the cinema debut of famous actor Vijaya
Kumaratunga.
</item 40>

<item 41>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 41>

<item 42>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 42>

<item 43>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 43>

<item 44>
Moonraker (film)
At the Rio de Janeiro location, many months later, Roger Moore arrived several days later than scheduled for shooting due to recurrent health problems and an
attack of kidney stones that he had suffered while in France. After arriving in Rio de Janeiro, Moore was immediately whisked off the plane and went straight to
hair and make - up work, before reboarding the plane, to film the sequence with him arriving as James Bond in the film. Sugarloaf Mountain was a prominent
location in the film, and during filming of the cable car sequence in which Bond and Goodhead are attacked by Jaws during mid-air transportation high above Rio
de Janeiro, the stuntman Richard Graydon slipped and narrowly avoided falling to his death. For the scene in which Jaws bites into the steel tramway cable with
his teeth, the cable was actually made of liquorice, although Richard Kiel was still required to use his steel dentures.
</item 44>

<item 45>
Devara Naadalli
Devara Naadalli (, "In God's Own Country") is a 2016 Indian Kannada language political thriller film written and directed by B. Suresha, inspired by an article
that appeared on "The Times of India" in 1998, of an incident that occurred in a town in coastal Karnataka. It features an ensemble cast of Prakash Raj, Achyuth
Kumar, Mandya Ramesh and Sihi Kahi Chandru.
</item 45>

<item 46>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 46>

<item 47>
The Beaches of Agnès
The Beaches of Agnès () is a 2008 French documentary film directed by Agnès Varda. The film is an autobiographical essay where Varda revisits places from her
past, reminisces about life and celebrates her 80th birthday on camera. Varda said it would most likely be her last film, but released the documentary Faces
Places a decade later.
</item 47>

<item 48>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 48>

<item 49>
Death Mills
Death Mills (or Die Todesmühlen) is a 1945 American film directed by Billy Wilder and produced by the United States Department of War. The film was intended for
German audiences to educate them about the atrocities committed by the Nazi regime. For the German version, "Die Todesmühlen", Hanus Burger is credited as the
writer and director, while Wilder supervised the editing. Wilder is credited with directing the English-language version.
</item 49>

<item 50>
Apur Panchali
Apur Panchali is a 2013 Bengali film directed by Kaushik Ganguly and produced by Shree Venkatesh Films. It is based on the life of Subir Banerjee, the actor who
played Apu in "Pather Panchali" (1955), the first film of Satyajit Ray's Apu trilogy. Director Kaushik Ganguly won the award of best director for "Apur
Panchali" in the 44th International Film Festival of India (IFFI) in November 2013. The director mentioned in an interview that he found similarities between
certain parts of the life of Subir Banerjee and the iconic character Apu. The film uses several minutes of footage from "Pather Panchali" in its narrative.
</item 50>
=== END ITEM id=e0ea84807c5960c6 ===
