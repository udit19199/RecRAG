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

=== ITEM id=c8874b7adcaa1d31 ===
Gold sentences and facts:
Sentence 0: The Minikahda Club is a golf club and course located in southwest Minneapolis, Minnesota, just west of Lake Calhoun. The course hosted the U.S. Open in 1916, the U.S. Amateur in 1927, and the Walker Cup in 1957.
  Fact 0.0: The Minikahda Club is a golf club.
  Fact 0.1: The Minikahda Club is a golf course.
  Fact 0.2: The Minikahda Club is located in southwest Minneapolis, Minnesota.
  Fact 0.3: The Minikahda Club is located just west of Lake Calhoun.
Sentence 1: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 1.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 1.1: Minneapolis lies just north of the confluence of the Mississippi River and the Minnesota River.
  Fact 1.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 1.3: Minneapolis is abundantly rich in water.
  Fact 1.4: Minneapolis has 13 lakes.
  Fact 1.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 1.6: Many of Minneapolis's water features are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 1.7: Minneapolis was once the world's flour milling capital.
  Fact 1.8: Minneapolis was once a hub for timber.
  Fact 1.9: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 1.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 1.11: The Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 1.12: Minneapolis is an integral link to the global economy.
  Fact 1.13: Minneapolis is categorized as a global city.
Sentence 2: The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the Mississippi River at the city of Cairo, Illinois.
  Fact 2.0: The river follows a roughly southwest and then west-northwest course until Cincinnati.
  Fact 2.1: The river then bends to a west-southwest course for most of its length.
  Fact 2.2: The course forms the northern borders of West Virginia and Kentucky.
  Fact 2.3: The course forms the southern borders of Ohio, Indiana and Illinois.
  Fact 2.4: The course joins the Mississippi River at the city of Cairo, Illinois.

Retrieved items:
<item 1>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 1>

<item 2>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 2>

<item 3>
Oklahoma City
The city is roughly bisected by the North Canadian River (recently renamed the Oklahoma River inside city limits). The North Canadian once had sufficient flow
to flood every year, wreaking destruction on surrounding areas, including the central business district and the original Oklahoma City Zoo. In the 1940s, a dam
was built on the river to manage the flood control and reduced its level. In the 1990s, as part of the citywide revitalization project known as MAPS, the city
built a series of low-water dams, returning water to the portion of the river flowing near downtown. The city has three large lakes: Lake Hefner and Lake
Overholser, in the northwestern quarter of the city; and the largest, Lake Stanley Draper, in the sparsely populated far southeast portion of the city.
</item 3>

<item 4>
Allegheny River
The Allegheny River (/ ˌæləˈɡeɪni / AL - ə - GAY - nee) is a principal tributary of the Ohio River; it is located in the Eastern United States. The Allegheny
River joins with the Monongahela River to form the Ohio River at the ``Point ''of Point State Park in Downtown Pittsburgh, Pennsylvania. The Allegheny River is,
by volume, the main headstream of the Ohio River.
</item 4>

<item 5>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 5>

<item 6>
The Minikahda Club
The Minikahda Club is a golf club and course located in southwest Minneapolis, Minnesota, just west of Lake Calhoun. The course hosted the U.S. Open in 1916,
the U.S. Amateur in 1927, and the Walker Cup in 1957.
</item 6>

<item 7>
List of crossings of the Kiskiminetas River
This is a complete list of bridges and dams that span the Kiskiminetas River from its confluence at the Conemaugh River and Loyalhanna Creek to its mouth at the
Allegheny River.
</item 7>

<item 8>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 8>

<item 9>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 9>

<item 10>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 10>
=== END ITEM id=c8874b7adcaa1d31 ===

=== ITEM id=f963709df63a587a ===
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
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 1>

<item 2>
WHOS
WHOS (800 AM, "The Big Talker") is a radio station licensed to serve Decatur, Alabama, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Capstar TX Limited Partnership. WHOS is one of five stations in the Huntsville, Alabama, market owned by iHeartMedia, Inc.. The
station is also simulcast on WBHP at 1230 AM in Huntsville, a 106.5 FM broadcast translator in Huntsville, and on WQRV-HD2 (HD Radio). Its studios are located
in Madison, Alabama and its transmitter is located in West Decatur, Alabama.
</item 2>

<item 3>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 3>

<item 4>
WNAM
WNAM (1280 AM) is an adult standards formatted radio station licensed to Neenah-Menasha, Wisconsin, that serves the Appleton-Oshkosh area. The station is owned
by Cumulus Media. It uses the "America's Best Music" format supplied by co-owned Westwood One, that combines soft oldies and soft adult contemporary music with
a few standards songs each hour.
</item 4>

<item 5>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 5>

<item 6>
WWPT
WWPT (90.3 FM, "Wrecker Radio") is a high school radio station licensed to serve Westport, Connecticut. The station is owned by Staples High School and licensed
to the Westport Board of Education. It airs a high school radio format.
</item 6>

<item 7>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 7>

<item 8>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 8>

<item 9>
WRLS-FM
WRLS-FM (92.3 FM) is a radio station licensed to serve the community of Hayward, Wisconsin, United States. The station's broadcast license is held by
Vacationland Broadcasting, Inc.
</item 9>

<item 10>
WRGV
WRGV (107.3 FM) is a radio station licensed to serve the community of Pensacola, Florida, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Clear Channel Broadcasting Licenses, Inc. WRGV broadcasts an urban contemporary music format to the greater Pensacola, Florida,
and Mobile, Alabama, area. Its studios are located located inside the building of unrelated television station WKRG on Broadcast Drive in Mobile, and the
transmitter is near Robertsdale, Alabama.
</item 10>

<item 11>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 11>

<item 12>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 12>

<item 13>
WUSH
WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia, serving Hampton Roads. WUSH is owned and operated by Sinclair
Telecable, Inc.
</item 13>

<item 14>
WRMN
WRMN (1410 AM) is an American radio station licensed to serve the community of Elgin, Illinois. The station's broadcast license is held by Elgin Community
Broadcasting LLC.
</item 14>

<item 15>
WADK
WADK (1540 AM) is a radio station licensed to serve Newport, Rhode Island. The station is owned by 3G Broadcasting, Inc. It airs a News/Talk format, with Jazz
airing each weekend and local high school football and Salve Regina University college football home games during the autumn.
</item 15>

<item 16>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 16>

<item 17>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 17>

<item 18>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 18>

<item 19>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 19>

<item 20>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 20>
=== END ITEM id=f963709df63a587a ===

=== ITEM id=6580dbab32cb42ae ===
Gold sentences and facts:
Sentence 0: Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup 1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final 27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
  Fact 0.0: On 5 November 1887 at Wellington Road, home team Aston Villa won 4-0 in the FA Cup 2nd Round
  Fact 0.1: On 23 March 1901 at Muntz Street, home team Small Heath drew 0-0 in the FA Cup Quarter Final
  Fact 0.2: On 27 March 1901 at Villa Park, home team Aston Villa won 1-0 in the FA Cup Quarter Final replay
  Fact 0.3: On 23 May 1963 at St Andrew's, home team Birmingham City won 3-1 in the League Cup Final 1st leg, attended by 31,850
  Fact 0.4: On 27 May 1963 at Villa Park, home team Aston Villa drew 0-0 in the League Cup Final 2nd leg, attended by 37,921
  Fact 0.5: On 27 September 1988 at St Andrew's, home team Birmingham City lost 0-2 in the League Cup 2nd Round 1st leg
  Fact 0.6: On 12 October 1988 at Villa Park, home team Aston Villa won 5-0 in the League Cup 2nd Round 2nd leg
  Fact 0.7: On 9 November 1988 at Villa Park, home team Aston Villa won 6-0 in the Full Members Cup 1st Round, attended by 8,324
  Fact 0.8: On 21 September 1993 at St Andrew's, home team Birmingham City lost 0-1 in the League Cup 2nd Round 1st leg, attended by 27,815
  Fact 0.9: On 6 October 1993 at Villa Park, home team Aston Villa won 1-0 in the League Cup 2nd Round 2nd leg, attended by 35,856
  Fact 0.10: On 1 December 2010 at St Andrew's, home team Birmingham City won 2-1 in the League Cup Quarter Final, attended by 27,679
  Fact 0.11: On 22 September 2015 at Villa Park, home team Aston Villa won 1-0 in the League Cup 3rd Round, attended by 34,442
Sentence 1: Born in Kenilworth, Warwickshire, Hollis deputised as Small Heath's goalkeeper for England international Chris Charsley, an amateur whose career in the Birmingham City Police entailed his frequent absence from footballing duties. He made 49 appearances in all senior competitions, including 17 in Small Heath's last season in the Football Alliance and 31 in their first two seasons in the Football League. In 1894, Hollis's amateur status was reinstated and he joined Bournbrook F.C., retiring from the game in 1897.
  Fact 1.0: Hollis was born in Kenilworth, Warwickshire
  Fact 1.1: Hollis deputised as Small Heath's goalkeeper for England international Chris Charsley
  Fact 1.2: Chris Charsley was an amateur whose career in the Birmingham City Police entailed frequent absence from footballing duties
  Fact 1.3: Hollis made 49 appearances in all senior competitions
  Fact 1.4: Hollis made 17 appearances in Small Heath's last season in the Football Alliance
  Fact 1.5: Hollis made 31 appearances in Small Heath's first two seasons in the Football League
  Fact 1.6: In 1894, Hollis's amateur status was reinstated
  Fact 1.7: In 1894, Hollis joined Bournbrook F.C.
  Fact 1.8: Hollis retired from the game in 1897
Sentence 2: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened a silversmith's business after his retirement from the game.
  Fact 2.0: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final
  Fact 2.1: The Trophy was never recovered despite a £10 reward
  Fact 2.2: According to the Police, the Trophy was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning
  Fact 2.3: Cash from a drawer was taken along with the Trophy
  Fact 2.4: The cup was replaced by a copy of the original
  Fact 2.5: The copy was made by Howard Vaughton, the former Aston Villa player and England international
  Fact 2.6: Howard Vaughton had opened a silversmith's business after his retirement from the game

Retrieved items:
<item 1>
1923 FA Cup Final
The 1923 FA Cup Final was an association football match between Bolton Wanderers and West Ham United on 28 April 1923 at the original Wembley Stadium in London.
The showpiece match of English football's primary cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the first
football match to be played at Wembley Stadium. King George V was in attendance to present the trophy to the winning team.
</item 1>

<item 2>
1914 FA Cup Final
The 1914 FA Cup Final was a football match between Burnley and Liverpool on 25 April 1914 at Crystal Palace, London. It was the final match of the 1913–14 FA
Cup, the 43rd season of the country's primary cup competition, the Football Association Challenge Cup, better known as the FA Cup. Both teams were appearing in
their first final.
</item 2>

<item 3>
1894–95 FA Cup
The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered
despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash
from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened
a silversmith's business after his retirement from the game.
</item 3>

<item 4>
1872 FA Cup Final
The 1872 FA Cup Final was a football match between Wanderers and Royal Engineers on 16 March 1872 at Kennington Oval in London. It was the final of the first
staging of the Football Association Challenge Cup (known in the modern era as the FA Cup), which became the primary cup competition in English football and the
oldest football competition in the world. Fifteen teams entered the competition in its first season and, due to the rules in place at the time, Wanderers
reached the final having won only one match in the four preceding rounds. In the semi-finals, they drew with the Scottish club Queen's Park, but reached the
final when the Scots withdrew from the competition as they could not afford to return to London for a replay.
</item 4>

<item 5>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 5>

<item 6>
Second City derby
Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small
Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League
Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League
Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup
1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,
</item 6>

<item 7>
1976 FA Cup Final
United had finished third in the First Division that season, and were strong favourites, while unfancied Southampton had finished sixth in the Second Division.
In one of the biggest shocks in the history of the final, Southampton won 1 -- 0 through an 83rd - minute goal from Bobby Stokes. It was the first time
Southampton won a major trophy.
</item 7>

<item 8>
George Hollis (footballer)
Born in Kenilworth, Warwickshire, Hollis deputised as Small Heath's goalkeeper for England international Chris Charsley, an amateur whose career in the
Birmingham City Police entailed his frequent absence from footballing duties. He made 49 appearances in all senior competitions, including 17 in Small Heath's
last season in the Football Alliance and 31 in their first two seasons in the Football League. In 1894, Hollis's amateur status was reinstated and he joined
Bournbrook F.C., retiring from the game in 1897.
</item 8>

<item 9>
1959 FA Cup Final
1959 FA Cup Final Event 1958 -- 59 FA Cup Nottingham Forest Luton Town Date 2 May 1959 Venue Wembley Stadium, London Referee Jack Clough (Bolton) Attendance
100,000 ← 1958 1960 →
</item 9>

<item 10>
West Ham United F.C.
Premier League: Home: 6 -- 0 v Barnsley 10 January 1998 Away: 5 -- 0 v Derby County 10 November 2007
</item 10>
=== END ITEM id=6580dbab32cb42ae ===

=== ITEM id=45fca2db02e1aab5 ===
Gold sentences and facts:
Sentence 0: During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions from him.
  Fact 0.0: Deshin Shekpa travelled beginning in 1403.
  Fact 0.1: Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing.
  Fact 0.2: The visit to Nanjing was to take place by April 10, 1407.
  Fact 0.3: Norbu writes that the Yongle Emperor followed the tradition of Mongol emperors and their reverence for the Sakya lamas.
  Fact 0.4: Norbu writes that the Yongle Emperor showed an enormous amount of deference towards Deshin Shekpa.
  Fact 0.5: The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa.
  Fact 0.6: The Yongle Emperor did not require the Karmapa to kowtow like a tributary vassal.
  Fact 0.7: According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left.
  Fact 0.8: According to Karma Thinley, the emperor gave the Karmapa a throne higher than the emperor's own.
  Fact 0.9: Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama.
  Fact 0.10: Rossabi and others write that Kublai would 'sit on a lower platform than the Tibetan cleric' when receiving religious instructions from Phagpa.
Sentence 1: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the Karmapa:
  Fact 1.0: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor.
  Fact 1.1: The Zhengtong Emperor reigned from 1435 to 1449.
  Fact 1.2: The edict was addressed to the Karmapa in 1445.
  Fact 1.3: The edict was written after the Karmapa's agent had brought holy relics to the Ming court.
  Fact 1.4: The Zhengtong Emperor had a message delivered to the Great Treasure Prince of Dharma, the Karmapa.
Sentence 2: According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010. The statistics in 2011 estimated the total population to be 8.11 million. The birth rate was 8.86 percent and the death rate was 6.88 percent. The urban area had a population of 6.47 million people. The sex ratio of the city population was 107.31 males to 100 females.
  Fact 2.0: According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010.
  Fact 2.1: The statistics in 2011 estimated the total population of the City of Nanjing to be 8.11 million.
  Fact 2.2: The birth rate in Nanjing was 8.86 percent.
  Fact 2.3: The death rate in Nanjing was 6.88 percent.
  Fact 2.4: The urban area of Nanjing had a population of 6.47 million people.
  Fact 2.5: The sex ratio of the city population of Nanjing was 107.31 males to 100 females.

Retrieved items:
<item 1>
Sino-Tibetan relations during the Ming dynasty
During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that
the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin
Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma
Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement
made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions
from him.
</item 1>

<item 2>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 2>

<item 3>
Emperor Yuan of Liang
Emperor Yuan of Liang () (16 September 508 – 27 January 555), personal name Xiao Yi (蕭繹), courtesy name Shicheng (世誠), nickname Qifu (七符), was an emperor of the
Chinese Liang Dynasty. After his father Emperor Wu and brother Emperor Jianwen were successively taken hostage and controlled by the rebel general Hou Jing,
Xiao Yi was largely viewed as the "de facto" leader of Liang, and after defeating Hou in 552 declared himself emperor. In 554, after offending Yuwen Tai, the
paramount general of rival Western Wei, Western Wei forces descended on and captured his capital Jiangling (江陵, in modern Jingzhou, Hubei), executing him and
instead declaring his nephew Xiao Cha (Emperor Xuan) the Emperor of Liang.
</item 3>

<item 4>
Sino-Tibetan relations during the Ming dynasty
The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written
after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the
Karmapa:
</item 4>

<item 5>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 5>

<item 6>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 6>

<item 7>
Sino-Tibetan relations during the Ming dynasty
In order to seek out the Karmapa, the Yongle Emperor dispatched his eunuch Hou Xian and the Buddhist monk Zhi Guang (d. 1435) to Tibet. Traveling to Lhasa
either through Qinghai or via the Silk Road to Khotan, Hou Xian and Zhi Guang did not return to Nanjing until 1407.
</item 7>

<item 8>
Nanjing
According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010. The statistics in 2011 estimated the total
population to be 8.11 million. The birth rate was 8.86 percent and the death rate was 6.88 percent. The urban area had a population of 6.47 million people. The
sex ratio of the city population was 107.31 males to 100 females.
</item 8>

<item 9>
Sino-Tibetan relations during the Ming dynasty
Throughout the following month, the Yongle Emperor and his court showered the Karmapa with presents. At Linggu Temple in Nanjing, he presided over the religious
ceremonies for the Yongle Emperor's deceased parents, while twenty-two days of his stay were marked by religious miracles that were recorded in five languages
on a gigantic scroll that bore the Emperor's seal. During his stay in Nanjing, Deshin Shekpa was bestowed the title "Great Treasure Prince of Dharma" by the
Yongle Emperor. Elliot Sperling asserts that the Yongle Emperor, in bestowing Deshin Shekpa with the title of "King" and praising his mystical abilities and
miracles, was trying to build an alliance with the Karmapa as the Mongols had with the Sakya lamas, but Deshin Shekpa rejected the Yongle Emperor's offer. In
fact, this was the same title that Kublai Khan had offered the Sakya Phagpa lama, but Deshin Shekpa persuaded the Yongle Emperor to grant the title to religious
leaders of other Tibetan Buddhist sects.
</item 9>

<item 10>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 10>
=== END ITEM id=45fca2db02e1aab5 ===

=== ITEM id=4db04fc7573b2fd6 ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 0.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.2: Myanmar lies along the Indian and Eurasian Plates, to the southeast of the Himalayas.
  Fact 0.3: To Myanmar's west is the Bay of Bengal.
  Fact 0.4: To Myanmar's south is the Andaman Sea.
  Fact 0.5: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 1.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 1.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 1.2: Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
Sentence 2: The most common way for travellers to enter the country seems to be by air. According to the website Lonely Planet, getting into Myanmar is problematic: "No bus or train service connects Myanmar with another country, nor can you travel by car or motorcycle across the border – you must walk across.", and states that, "It is not possible for foreigners to go to/from Myanmar by sea or river." There are a small number of border crossings that allow the passage of private vehicles, such as the border between Ruili (China) to Mu-se, the border between Htee Kee (Myanmar) and Ban Phu Nam Ron (Thailand) (the most direct border between Dawei and Kanchanaburi), and the border between Myawaddy (Myanmar) and Mae Sot (Thailand). At least one tourist company has successfully run commercial overland routes through these borders since 2013. "From Mae Sai (Thailand) you can cross to Tachileik, but can only go as far as Kengtung. Those in Thailand on a visa run can cross to Kawthaung but cannot venture farther into Myanmar."
  Fact 2.0: The most common way for travellers to enter Myanmar seems to be by air.
  Fact 2.1: According to the website Lonely Planet, getting into Myanmar is problematic.
  Fact 2.2: Lonely Planet states: "No bus or train service connects Myanmar with another country, nor can you travel by car or motorcycle across the border – you must walk across."
  Fact 2.3: Lonely Planet states: "It is not possible for foreigners to go to/from Myanmar by sea or river."
  Fact 2.4: There are a small number of border crossings that allow the passage of private vehicles, such as the border between Ruili (China) and Mu-se.
  Fact 2.5: There is a border between Htee Kee (Myanmar) and Ban Phu Nam Ron (Thailand), the most direct border between Dawei and Kanchanaburi, that allows the passage of private vehicles.
  Fact 2.6: There is a border between Myawaddy (Myanmar) and Mae Sot (Thailand) that allows the passage of private vehicles.
  Fact 2.7: At least one tourist company has successfully run commercial overland routes through these borders since 2013.
  Fact 2.8: Lonely Planet states: "From Mae Sai (Thailand) you can cross to Tachileik, but can only go as far as Kengtung."
  Fact 2.9: Lonely Planet states: "Those in Thailand on a visa run can cross to Kawthaung but cannot venture farther into Myanmar."
Sentence 3: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to protect them from an invasion by the Siamese army in 1827.
  Fact 3.0: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos.
  Fact 3.1: Many Laotians believe That Dam is inhabited by a seven-headed nāga.
  Fact 3.2: The seven-headed nāga tried to protect Laotians from an invasion by the Siamese army in 1827.

Retrieved items:
<item 1>
United States men's national soccer team
In the 2009 Confederations Cup, they eliminated top - ranked Spain in the semi-finals before losing to Brazil in the final, their only appearance in a final.
The team failed to qualify for the 2018 World Cup, having been eliminated in continental qualifying, ending the streak of consecutive World Cups at seven.
</item 1>

<item 2>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 2>

<item 3>
1994 FIFA World Cup
Brazil won the tournament after beating Italy 3 -- 2 in a penalty shootout at the Rose Bowl in Pasadena, California near Los Angeles, after the game had ended 0
-- 0 after extra time. It was the first World Cup final to be decided on penalties. The victory made Brazil the first nation to win four World Cup titles.
Greece, Nigeria and Saudi Arabia made their first appearances at the tournament, as did Russia, following the breakup of the Soviet Union. A united Germany team
took part in the tournament, as the country was reunified in 1990, a few months after West Germany's victory in the 1990 World Cup.
</item 3>

<item 4>
FIFA World Cup
The current format of the competition involves a qualification phase, which currently takes place over the preceding three years, to determine which teams
qualify for the tournament phase, which is often called the World Cup Finals. After this, 32 teams, including the automatically qualifying host nation (s),
compete in the tournament phase for the title at venues within the host nation (s) over a period of about a month.
</item 4>

<item 5>
Kanthaugen Freestyle Arena
Venue planning started after Lillehammer was awarded the Olympics in 1988. In the bid, Kanthaugen had been envisaged as the site of the sliding center. In 1989,
the Lillehammer Olympic Organizing Committee (LOOC) proposed that the ski jumping hill and ski stadium instead be located there. Placing venues at Kanthaugen
was controversial, as it would result in permanent encroachments in the one of the town's main recreational areas. Ultimately, only the freestyle arena and ski
jump were placed at Kanthaugen, with the ski stadium placed further away from town. Kanthaugen Freestyle Arena was along with Lysgårdsbakken designed by Økaw
Arkitekter. The area development plan was passed in August 1991. The responsibility for construction originally rested on Lillehammer Municipality, but LOOC
took over responsibility in November 1991. The decision to include aerials in the Olympic program was made in October 1992.
</item 5>

<item 6>
2018 FIFA World Cup
2018 FIFA World Cup Чемпионат мира по футболу FIFA 2018 Chempionat mira po futbolu FIFA 2018 2018 FIFA World Cup official logo Tournament details Host country
Russia Dates 14 June -- 15 July Teams 32 (from 5 confederations) Venue (s) 12 (in 11 host cities) Final positions Champions France (2nd title) Runners - up
Croatia Third place Belgium Fourth place England Tournament statistics Matches played 64 Goals scored 169 (2.64 per match) Attendance 3,031,768 (47,371 per
match) Top scorer (s) Harry Kane (6 goals) Best player (s) Luka Modrić Best young player Kylian Mbappé Best goalkeeper Thibaut Courtois Fair play award Spain ←
2014 2022 →
</item 6>

<item 7>
FIFA Women's World Cup
The FIFA Women's World Cup is an international football competition contested by the senior women's national teams of the members of Fédération Internationale
de Football Association (FIFA), the sport's global governing body. The competition has been held every four years since 1991, when the inaugural tournament,
then called the FIFA Women's World Championship, was held in China.
</item 7>

<item 8>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 8>

<item 9>
Dubai
Dubai (/ duːˈbaɪ / doo - BY; Arabic: دبي ‎ Dubay, Gulf pronunciation: (dʊˈbɑj)) is the largest and most populous city in the United Arab Emirates (UAE). It is
located on the southeast coast of the Persian Gulf and is the capital of the Emirate of Dubai, one of the seven emirates that make up the country. Abu Dhabi and
Dubai are the only two emirates to have veto power over critical matters of national importance in the country's Federal Supreme Council. The city of Dubai is
located on the emirate's northern coastline and heads the Dubai - Sharjah - Ajman metropolitan area. Dubai will host World Expo 2020.
</item 9>

<item 10>
Brazil at the 2006 FIFA World Cup
The Brazilian team played until the quarter - finals, where they were defeated by France, finishing the tournament in the fifth place -- for the third time in
history (1954 and 1986 were the previous instances).
</item 10>

<item 11>
South Africa at the Rugby World Cup
South Africa have played at six of the eight Rugby World Cup tournaments, having been unable to compete in the first two tournaments due to a sports boycott
during the apartheid era. Following the end of apartheid, they hosted the 1995 Rugby World Cup and won the tournament, and were champions again at the 2007
tournament in France. With two tournament wins, they are one of the three best performing teams, along with Australia who have also won twice, and New Zealand
with three wins, the only team to do better.
</item 11>

<item 12>
Cricket World Cup
Sri Lanka as a co-host of the 1996 Cricket World Cup was the first host to win the tournament though the final was held in Pakistan. India won in 2011 as host
and was the first team to win in a final played in their own country. Australia repeated the feat in 2015. England is the only other host to have made the
final, in 1979. Other countries which have achieved or equalled their best World Cup results while co-hosting the tournament are New Zealand as finalists in
2015; Zimbabwe who reached the Super Six in 2003; and Kenya as semi-finalists in 2003. In 1987, co-hosts India and Pakistan both reached the semi-finals, but
were eliminated by Australia and England respectively. Australia in 1992, England in 1999, South Africa in 2003, and Bangladesh in 2011 have been the host teams
that were eliminated in the first round.
</item 12>

<item 13>
Cricket World Cup
The first World Cup was organised in England in June 1975, with the first ODI cricket match having been played only four years earlier. However, a separate
Women's Cricket World Cup had been held two years before the first men's tournament, and a tournament involving multiple international teams had been held as
early as 1912, when a triangular tournament of Test matches was played between Australia, England and South Africa. The first three World Cups were held in
England. From the 1987 tournament onwards, hosting has been shared between countries under an unofficial rotation system, with fourteen ICC members having
hosted at least one match in the tournament.
</item 13>

<item 14>
Dominican Republic
The Dominican Republic (Spanish: República Dominicana (reˈpuβliˌka ðoˌminiˈkana)) is a country located in the island of Hispaniola, in the Greater Antilles
archipelago of the Caribbean region. It occupies the eastern five - eighths of the island, which it shares with the nation of Haiti, making Hispaniola one of
two Caribbean islands, along with Saint Martin, that are shared by two countries. The Dominican Republic is the second - largest Caribbean nation by area (after
Cuba) at 48,445 square kilometers (18,705 sq mi), and third by population with approximately 10 million people, of which approximately three million live in the
metropolitan area of Santo Domingo, the capital city.
</item 14>

<item 15>
United States men's national soccer team
The United States men's national soccer team is controlled by the United States Soccer Federation and competes in the Confederation of North, Central American
and Caribbean Association Football. The team has appeared in ten FIFA World Cups, including the first in 1930, where they reached the semi-finals. The U.S.
participated in the 1934 and 1950 World Cups, winning 1 -- 0 against England in the latter. After 1950, the U.S. did not qualify for the World Cup until 1990.
The U.S. hosted the 1994 World Cup, where they lost to Brazil in the round of sixteen. They qualified for five more consecutive World Cups after 1990 (for a
total of seven straight appearances, a feat shared with only seven other nations), becoming one of the tournament's regular competitors and often advancing to
the knockout stage. The U.S. reached the quarter - finals of the 2002 World Cup, where they lost to Germany.
</item 15>

<item 16>
1998 FIFA World Cup
The tournament was won by host country France, who beat defending champions Brazil 3 -- 0 in the final. France won their first title, becoming the seventh
nation to win a World Cup, and the sixth (after Uruguay, Italy, England, West Germany and Argentina) to win the tournament on home soil. Croatia, Jamaica, Japan
and South Africa made their first appearances in the finals.
</item 16>

<item 17>
Oklahoma City
Oklahoma City is the annual host of the Big 12 Baseball Tournament, the World Cup of Softball, and the annual NCAA Women's College World Series. The city has
held the 2005 NCAA Men's Basketball First and Second round and hosted the Big 12 Men's and Women's Basketball Tournaments in 2007 and 2009. The major
universities in the area – University of Oklahoma, Oklahoma City University, and Oklahoma State University – often schedule major basketball games and other
sporting events at Chesapeake Energy Arena and Chickasaw Bricktown Ballpark, although most home games are played at their campus stadiums.
</item 17>

<item 18>
2026 FIFA World Cup
''Therefore, the 2026 World Cup could be hosted by one of the remaining four confederations: CONCACAF (North America; last hosted in 1994), CAF (Africa; last
hosted in 2010), CONMEBOL (South America; last hosted in 2014), or OFC (Oceania, never hosted before), or potentially by UEFA in case no bid from those four met
the requirements.
</item 18>

<item 19>
Germans
Since the 2006 FIFA World Cup, the internal and external evaluation of Germany's national image has changed. In the annual Nation Brands Index global survey,
Germany became significantly and repeatedly more highly ranked after the tournament. People in 20 different states assessed the country's reputation in terms of
culture, politics, exports, its people and its attractiveness to tourists, immigrants and investments. Germany has been named the world's second most valued
nation among 50 countries in 2010. Another global opinion poll, for the BBC, revealed that Germany is recognised for the most positive influence in the world in
2010. A majority of 59% have a positive view of the country, while 14% have a negative view.
</item 19>

<item 20>
Fatorda Stadium
In 2006, before the 2007–08 I-League, all four Goan clubs (Dempo S.C., Churchill Brothers S.C., Salgaocar S.C., and Sporting Clube de Goa) announced that The
Fatorda would be used as the home for all four teams' I-League matches. In 2014 Indian Super League club FC Goa announced it as their home ground.
</item 20>

<item 21>
Dodi Island
Dodi Island is an island in Ghana, located off the shore of Lake Volta. It is a tourist destination and a land place for the cruise ship, Dodi Princess.
</item 21>

<item 22>
1986 FIFA World Cup
The 1986 FIFA World Cup, the 13th FIFA World Cup, was held in Mexico from 31 May to 29 June 1986. The tournament was the second to feature a 24 - team format.
With European nations not allowed to host after the previous World Cup in Spain, Colombia had been originally chosen to host the competition by FIFA but,
largely due to economic reasons, was not able to do so and officially resigned in 1982. Mexico was selected as the new host in May 1983. This was the third FIFA
World Cup tournament in succession that was hosted by a Hispanophonic country, after Spain in 1982, and Argentina in 1978.
</item 22>

<item 23>
Switzerland
Swiss are fans of football and the national team is nicknamed the 'Nati'. The headquarters of the sport's governing body, the International Federation of
Association Football (FIFA), is located in Zürich. Switzerland hosted the 1954 FIFA World Cup, and was the joint host, with Austria, of the Euro 2008
tournament. The Swiss Super League is the nation's professional club league. For the Brasil 2014 World Cup finals tournament, the country's German-speaking
cantons will be closely monitored by local police forces to prevent celebrations beyond one hour after matches end. Europe's highest football pitch, at 2,000
metres (6,600 ft) above sea level, is located in Switzerland and is named the Ottmar Hitzfeld Stadium.
</item 23>

<item 24>
2017 FIFA Confederations Cup
Russia was announced as the host on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in four
different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third time
the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six winners
of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 24>

<item 25>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 25>

<item 26>
Gamkapoort Dam
Gamkapoort Dam is a gravity type dam located on the Gamka River, near Prince Albert, Western Cape, South Africa. It was established in 1969 and its primary
purpose is for flood control.
</item 26>

<item 27>
FIFA World Cup
FIFA World Cup Founded 1930; 88 years ago (1930) Region International (FIFA) Number of teams 32 (finals) 211 (eligible to enter qualification) Related
competitions FIFA Confederations Cup Current champions France (2nd title) Most successful team (s) Brazil (5 titles) Television broadcasters List of
broadcasters Website fifa.com/worldcup/
</item 27>

<item 28>
2009 FIFA Beach Soccer World Cup
The 2009 FIFA Beach Soccer World Cup was the fifth edition of the FIFA Beach Soccer World Cup, governed by FIFA. Previous editions before 2005 were not governed
by FIFA and were held under the title "Beach Soccer World Championships". Overall, this was the fifteenth edition of the World Cup since its establishment in
1995. It took place in Dubai, the United Arab Emirates, the second tournament to take place outside Brazil and the last tournament to take place on an annual
basis, between 16 November and 22 November 2009. The winners of the tournament were Brazil, who won their fourth consecutive FIFA Beach Soccer World Cup title
and their thirteenth title overall.
</item 28>

<item 29>
2018 FIFA World Cup
The 2018 FIFA World Cup will be the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is scheduled to take place in Russia from 14 June to 15 July 2018, after the country was awarded the hosting rights on 2 December 2010.
This will be the first World Cup held in Europe since the 2006 tournament in Germany; all but one of the stadium venues are in European Russia, west of the Ural
Mountains, to keep travel time manageable.
</item 29>

<item 30>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 30>

<item 31>
Laudium Oval
Laudium Oval is a cricket ground in Laudium, Gauteng South Africa. The ground was used during the 2005 Women's Cricket World Cup, hosting five group-stage
matches. It has also hosted two other women's One Day Internationals.
</item 31>

<item 32>
2018 FIFA World Cup
2018 FIFA World Cup Чемпионат мира по футболу 2018 (Chempionat mira po futbolu 2018) Tournament details Host country Russia Dates 14 June -- 15 July Teams 32
(from 5 confederations) Venue (s) 12 (in 11 host cities) ← 2014 2022 →
</item 32>

<item 33>
2026 FIFA World Cup
The FIFA Council went back and forth between 2013 and 2017 on limitations within hosting rotation based on the continental confederations. Originally, it was
set that bids to be host would not be allowed from countries belonging to confederations that hosted the two preceding tournaments. It was temporarily changed
to only prohibit countries belonging to the confederation that hosted the previous World Cup from bidding to host the following tournament, before the rule was
changed back to its prior state of two World Cups. However, the FIFA Council did make an exception to potentially grant eligibility to member associations of
the confederation of the second - to - last host of the FIFA World Cup in the event that none of the received bids fulfill the strict technical and financial
requirements. In March 2017, FIFA president Gianni Infantino confirmed that ``Europe (UEFA) and Asia (AFC) are excluded from the bidding following the selection
of Russia and Qatar in 2018 and 2022 respectively.
</item 33>

<item 34>
2018 Asia Cup
Originally, the tournament was scheduled to be played in India. It was moved to the United Arab Emirates, following ongoing political tensions between India and
Pakistan.
</item 34>

<item 35>
2015 Copa América
Originally, it was to be hosted by Brazil, as suggested by the Brazilian Football Confederation (CBF) in February 2011 due to CONMEBOL's rotation policy of
tournaments being held in alphabetical order. However, due to the organization of the 2013 FIFA Confederations Cup, 2014 FIFA World Cup and the 2016 Summer
Olympics in that country, Brazil decided against also hosting the Copa América. CONMEBOL’s president Nicolas Leoz had mentioned the possibility of the
tournament being organized in Mexico (despite this country not being a member of CONMEBOL) as part of the federation's centenary celebrations. Brazil and
Chile's Football Federations discussed the idea of swapping around the order of being hosts of the 2015 and 2019 tournaments. The swap was made official in May
2012.
</item 35>

<item 36>
Super Bowl
The location of the Super Bowl is chosen by the NFL well in advance, usually three to five years before the game. Cities place bids to host a Super Bowl and are
evaluated in terms of stadium renovation and their ability to host. In 2014, a document listing the specific requirements of Super Bowl hosts was leaked, giving
a clear list of what was required for a Super Bowl host. Much of the cost of the Super Bowl is to be assumed by the host community, although some costs are
enumerated within the requirements to be assumed by the NFL. Some of the host requirements include:
</item 36>

<item 37>
2018 FIFA World Cup
The 2018 FIFA World Cup will be the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is scheduled to take place in Russia from 14 June to 15 July 2018, after the country was awarded the hosting rights on 2 December 2010.
This will be the first World Cup held in Europe since 2006; all but one of the stadium venues are in European Russia, west of the Ural Mountains to keep travel
time manageable.
</item 37>

<item 38>
Switzerland
Lakes and glaciers cover about 6% of the national territory. The largest lake is Lake Geneva, in western Switzerland shared with France. The Rhône is both the
main source and outflow of Lake Geneva. Lake Constance is the second largest Swiss lake and, like the Lake Geneva, an intermediate step by the Rhine at the
border to Austria and Germany. While the Rhône flows into the Mediterranean Sea at the French Camarque region and the Rhine flows into the North Sea at
Rotterdam in the Netherlands, about 1000 km apart, both springs are only about 22 km apart from each other in the Swiss Alps.
</item 38>

<item 39>
Saint Helena
Sports played on the island include football, cricket, volleyball, tennis, golf, motocross, shooting sports and yachting. Saint Helena has sent teams to a
number of Commonwealth Games. Saint Helena is a member of the International Island Games Association. The Saint Helena cricket team made its debut in
international cricket in Division Three of the African region of the World Cricket League in 2011.
</item 39>

<item 40>
Navacerrada Dam
Navacerrada Dam is a reservoir at Navacerrada in the Community of Madrid, Spain. At an elevation of 1200 m, its maximum surface area is .
</item 40>

<item 41>
List of FIFA World Cup finals
The FIFA World Cup is an international association football competition established in 1930. It is contested by the men's national teams of the members of
Fédération Internationale de Football Association (FIFA), the sport's global governing body. The tournament has taken place every four years, except in 1942 and
1946, when the competition was cancelled due to World War II. The most recent World Cup, hosted by Brazil in 2014, was won by Germany, who beat Argentina 1 -- 0
after extra time.
</item 41>

<item 42>
Tallebudgera Creek Dam
The Tallebudgera Creek Dam, or colloquially Tally Dam, is a decommissioned embankment dam across the upper reaches of the Tallebudgera Creek, located in the
South East region of Queensland, Australia. The initial purpose of the dam from its establishment until its decommissioning during the 1970s was for the supply
of potable water to the Gold Coast region. There is no public access to the dam.
</item 42>

<item 43>
Switzerland
Switzerland lies between latitudes 45° and 48° N, and longitudes 5° and 11° E. It contains three basic topographical areas: the Swiss Alps to the south, the
Swiss Plateau or Central Plateau, and the Jura mountains on the west. The Alps are a high mountain range running across the central-south of the country,
comprising about 60% of the country's total area. The majority of the Swiss population live in the Swiss Plateau. Among the high valleys of the Swiss Alps many
glaciers are found, totalling an area of 1,063 square kilometres (410 sq mi). From these originate the headwaters of several major rivers, such as the Rhine,
Inn, Ticino and Rhône, which flow in the four cardinal directions into the whole of Europe. The hydrographic network includes several of the largest bodies of
freshwater in Central and Western Europe, among which are included Lake Geneva (also called le Lac Léman in French), Lake Constance (known as Bodensee in
German) and Lake Maggiore. Switzerland has more than 1500 lakes, and contains 6% of Europe's stock of fresh water.
</item 43>

<item 44>
2018 Wimbledon Championships
2018 Wimbledon Championships Date 2 -- 15 July Edition 132nd Grand Slam (ITF) Draw 128S / 64D / 48XD Prize money £34,000,000 Surface Grass Location Church Road
SW19, Wimbledon, London,
</item 44>

<item 45>
2018 FIFA World Cup
The 2018 FIFA World Cup is the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is currently ongoing in Russia starting from 14 June and will end with the final match on 15 July 2018. The country was awarded the
hosting rights on 2 December 2010.
</item 45>

<item 46>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 46>

<item 47>
2016 FIFA Club World Cup
The 2016 FIFA Club World Cup (officially known as the FIFA Club World Cup Japan 2016 presented by Alibaba YunOS Auto for sponsorship reasons) was the 13th
edition of the FIFA Club World Cup, a FIFA - organised international club football tournament between the champion clubs from each of the six continental
confederations, as well as the national league champion from the host country. The tournament was hosted by Japan. Real Madrid won their second Club World Cup,
defeating hosts Kashima Antlers in the final.
</item 47>

<item 48>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 48>

<item 49>
2017 FIFA Confederations Cup
Russia was announced as the hosts on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in
four different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third
time the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six
winners of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 49>

<item 50>
2018 Women's Softball World Championship
2018 Women's Softball World Championship Tournament details Host country Japan Dates 2 -- 12 August 2018 Teams 16 (from 5 continents) Defending champions United
States (2016) Final positions Champions United States (11th title) Runner - up Japan Third place Canada Fourth place Australia Tournament statistics Games
played 73
</item 50>
=== END ITEM id=4db04fc7573b2fd6 ===
