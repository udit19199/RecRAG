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

This file has 3 items.

=== ITEM id=a9c45e4e14d14fba ===
Gold sentences and facts:
Sentence 0: Manchester United Football Club is a professional football club based in Old Trafford , Greater Manchester , England , that competes in the Premier League , the top flight of English football . Nicknamed `` the Red Devils '' , the club was founded as Newton Heath LYR Football Club in 1878 , changed its name to Manchester United in 1902 and moved to its current stadium , Old Trafford , in 1910 .
  Fact 0.0: Manchester United Football Club is a professional football club.
  Fact 0.1: Manchester United Football Club is based in Old Trafford, Greater Manchester, England.
  Fact 0.2: Manchester United Football Club competes in the Premier League, the top flight of English football.
  Fact 0.3: Manchester United Football Club is nicknamed "the Red Devils".
  Fact 0.4: Manchester United Football Club was founded as Newton Heath LYR Football Club in 1878.
  Fact 0.5: Manchester United Football Club changed its name to Manchester United in 1902.
  Fact 0.6: Manchester United Football Club moved to its current stadium, Old Trafford, in 1910.

Retrieved items:
<item 1>
Manchester United F.C.
A key sponsorship relationship was with sportswear company Nike , who managed the club 's merchandising operation as part of a £ 303 million 13 - year
partnership between 2002 and 2015 . Through Manchester United Finance and the club 's membership scheme , One United , those with an affinity for the club can
purchase a range of branded goods and services . Additionally , Manchester United - branded media services -- such as the club 's dedicated television channel ,
MUTV -- have allowed the club to expand its fan base to those beyond the reach of its Old Trafford stadium .
</item 1>

<item 2>
Manchester United F.C.
The record was pushed steadily upwards before reaching its peak on 31 March 2007 , when 76,098 spectators saw Manchester United beat Blackburn Rovers 4 -- 1 ,
with just 114 seats ( 0.15 per cent of the total capacity of 76,212 ) unoccupied . In 2009 , reorganisation of the seating resulted in a reduction of capacity
by 255 to 75,957 . Manchester United has the second highest average attendance of European football clubs only behind Borussia Dortmund . Support Manchester
United is one of the most popular football clubs in the world , with one of the highest average home attendance in Europe . The club states that its worldwide
fan base includes more than 200 officially recognised branches of the Manchester United Supporters Club ( MUSC ) , in at least 24 countries . The club takes
advantage of this support through its worldwide summer tours . Accountancy firm and sports industry consultants Deloitte estimate that Manchester United has 75
million fans worldwide , while other estimates put this figure closer to 333 million .
</item 2>

<item 3>
Manchester United F.C.
Jump up ^ Ogden , Mark ( 7 April 2013 ) . `` Manchester United to sign £ 180m Aon deal to change name of Carrington training base '' . The Telegraph . Retrieved
28 January 2014 . Jump up ^ `` Admiral : Heritage '' . Admiral Sportswear . Archived from the original on 28 February 2009 . Retrieved 11 July 2010 . Jump up ^
Devlin ( 2005 ) , p. 149 . Jump up ^ Devlin ( 2005 ) , p. 148 . Jump up ^ Hamil ( 2008 ) , p. 127 . Jump up ^ `` Man Utd in £ 300m Nike deal '' . BBC News .
British Broadcasting Corporation . 3 November 2000 . Retrieved 24 June 2010 . Jump up ^ Wachman , Richard ( 24 April 2010 ) . `` Manchester United fans call on
corporate sponsors to back fight against Glazers '' . The Guardian . London : Guardian News and Media . Retrieved 14 July 2010 .
</item 3>

<item 4>
Manchester United F.C.
Newton Heath 's first league match at Bank Street was played against Burnley on 1 September 1893 , when 10,000 people saw Alf Farman score a hat - trick ,
Newton Heath 's only goals in a 3 -- 2 win . The remaining stands were completed for the following league game against Nottingham Forest three weeks later . In
October 1895 , before the visit of Manchester City , the club purchased a 2,000 - capacity stand from the Broughton Rangers rugby league club , and put up
another stand on the `` reserved side '' ( as distinct from the `` popular side '' ) . However , weather restricted the attendance for the Manchester City match
to just 12,000 . When the Bank Street ground was temporarily closed by bailiffs in 1902 , club captain Harry Stafford raised enough money to pay for the club 's
next away game at Bristol City and found a temporary ground at Harpurhey for the next reserves game against Padiham . Following financial investment , new club
president John Henry Davies paid £ 500 for the erection of a new 1,000 - seat stand at Bank Street .
</item 4>

<item 5>
Manchester United F.C.
These were dismantled in 1987 and replaced by a lighting system embedded in the roof of each stand , which remains in use today . The Taylor Report 's
requirement for an all - seater stadium lowered capacity at Old Trafford to around 44,000 by 1993 . In 1995 , the North Stand was redeveloped into three tiers ,
restoring capacity to approximately 55,000 . At the end of the 1998 -- 99 season , second tiers were added to the East and West Stands , raising capacity to
around 67,000 , and between July 2005 and May 2006 , 8,000 more seats were added via second tiers in the north - west and north - east quadrants . Part of the
new seating was used for the first time on 26 March 2006 , when an attendance of 69,070 became a new Premier League record .
</item 5>

<item 6>
Manchester United F.C.
$1.5 billion ) . Once the purchase was complete , the club was taken off the stock exchange . In July 2006 , the club announced a £ 660 million debt refinancing
package , resulting in a 30 per cent reduction in annual interest payments to £ 62 million a year . In January 2010 , with debts of £ 716.5 million ( $1.17
billion ) , Manchester United further refinanced through a bond issue worth £ 504 million , enabling them to pay off most of the £ 509 million owed to
international banks . The annual interest payable on the bonds -- which mature on 1 February 2017 -- is approximately £ 45 million per annum . Despite
restructuring , the club 's debt prompted protests from fans on 23 January 2010 , at Old Trafford and the club 's Trafford Training Centre . Supporter groups
encouraged match - going fans to wear green and gold , the colours of Newton Heath . On 30 January , reports emerged that the Manchester United Supporters '
Trust had held meetings with a group of wealthy fans , dubbed the `` Red Knights '' , with plans to buying out the Glazers ' controlling interest .
</item 6>

<item 7>
Manchester United F.C.
Within four years , the stadium had cover on all four sides , as well as the ability to hold approximately 50,000 spectators , some of whom could watch from the
viewing gallery atop the Main Stand . However , following Manchester United 's first league title in 1908 and the FA Cup a year later , it was decided that Bank
Street was too restrictive for Davies ' ambition ; in February 1909 , six weeks before the club 's first FA Cup title , Old Trafford was named as the home of
Manchester United , following the purchase of land for around £ 60,000 . Architect Archibald Leitch was given a budget of £ 30,000 for construction ; original
plans called for seating capacity of 100,000 , though budget constraints forced a revision to 77,000 . The building was constructed by Messrs Brameld and Smith
of Manchester . The stadium 's record attendance was registered on 25 March 1939 , when an FA Cup semi-final between Wolverhampton Wanderers and Grimsby Town
drew 76,962 spectators .
</item 7>

<item 8>
Manchester United F.C.
Nicknamed `` the Red Devils '' , the club was founded as Newton Heath LYR Football Club in 1878 , changed its name to Manchester United in 1902 and moved to its
current stadium , Old Trafford , in 1910 . Manchester United have won a record 20 League titles , 12 FA Cups , 5 League Cups and a record 21 FA Community
Shields . The club has also won three UEFA Champions Leagues , one UEFA Europa League , one UEFA Cup Winners ' Cup , one UEFA Super Cup , one Intercontinental
Cup and one FIFA Club World Cup . In 1998 -- 99 , the club became the first in the history of English football to achieve the treble of the Premier League , the
FA Cup and the UEFA Champions League . In 2016 -- 17 , by winning the UEFA Europa League , they became one of five clubs to have won all three main UEFA club
competitions . In addition , they became the only professional English club to have won every ongoing honour available to the first team that is organised by a
national or international governing body . The 1958 Munich air disaster claimed the lives of eight players .
</item 8>

<item 9>
Manchester United F.C.
: Nacional 1989 : Milan 1990 : Milan 1991 : Red Star Belgrade 1992 : São Paulo 1993 : São Paulo 1994 : Vélez Sársfield 1995 : Ajax 1996 : Juventus 1997 :
Borussia Dortmund 1998 : Real Madrid 1999 : Manchester United 2000 : Boca Juniors 2001 : Bayern Munich 2002 : Real Madrid 2003 : Boca Juniors 2004 : Porto FIFA
Club World Cup winners 2000 : Corinthians 2005 : São Paulo 2006 : Internacional 2007 : Milan 2008 : Manchester United 2009 : Barcelona 2010 : Internazionale
2011 : Barcelona 2012 : Corinthians 2013 : Bayern Munich 2014 : Real Madrid 2015 : Barcelona 2016 : Real Madrid 2017 : Real Madrid Football in Greater
Manchester Manchester FA Clubs ( List of ) Premier League & Football League ( tiers 1 -- 4 ) Manchester City Manchester United Bolton Wanderers Bury Oldham
Athletic Rochdale Wigan Athletic None Non-League ( tiers 5 -- 11 ) 5 None 6 Curzon Ashton F.
</item 9>

<item 10>
Manchester United F.C.
Manchester United F.C. - Wikipedia Manchester United F.C. Jump to : navigation , search `` MUFC '' and `` Manchester United '' redirect here . For other uses ,
see MUFC ( disambiguation ) . For the basketball team , see Manchester Eagles . Not to be confused with F.C. United of Manchester . Manchester United Full name
Manchester United Football Club Nickname ( s ) The Red Devils Short name MUFC Founded 1878 ; 140 years ago ( 1878 ) , as Newton Heath LYR F.C. 1902 ; 116 years
ago ( 1902 ) , as Manchester United F.C. Ground Old Trafford Ground Capacity 74,994 Owner Manchester United plc ( NYSE : MANU ) Co-chairmen Joel and Avram
Glazer Manager José Mourinho League Premier League 2016 -- 17 Premier League , 6th of 20 Website Club website Home colours Away colours Third colours Current
season Manchester United Football Club is a professional football club based in Old Trafford , Greater Manchester , England , that competes in the Premier
League , the top flight of English football .
</item 10>

<item 11>
Manchester United F.C.
Captain Harry Stafford found four local businessmen , including John Henry Davies ( who became club president ) , each willing to invest £ 500 in return for a
direct interest in running the club and who subsequently changed the name ; on 24 April 1902 , Manchester United was officially born . Under Ernest Mangnall ,
who assumed managerial duties in 1903 , the team finished as Second Division runners - up in 1906 and secured promotion to the First Division , which they won
in 1908 -- the club 's first league title . The following season began with victory in the first ever Charity Shield and ended with the club 's first FA Cup
title . Manchester United won the First Division for the second time in 1911 , but at the end of the following season , Mangnall left the club to join
Manchester City . In 1922 , three years after the resumption of football following the First World War , the club was relegated to the Second Division , where
it remained until regaining promotion in 1925 .
</item 11>

<item 12>
Manchester United F.C.
The team finished third in 2001 -- 02 , before regaining the title in 2002 -- 03 . They won the 2003 -- 04 FA Cup , beating Millwall 3 -- 0 in the final at the
Millennium Stadium in Cardiff to lift the trophy for a record 11th time . In the 2005 -- 06 season , Manchester United failed to qualify for the knockout phase
of the UEFA Champions League for the first time in over a decade , but recovered to secure a second - place league finish and victory over Wigan Athletic in the
2006 Football League Cup Final . The club regained the Premier League in the 2006 -- 07 and 2007 -- 08 seasons , and completed the European double by beating
Chelsea 6 -- 5 on penalties in the 2008 UEFA Champions League Final in Moscow 's Luzhniki Stadium . Ryan Giggs made a record 759th appearance for the club in
this game , overtaking previous record holder Bobby Charlton .
</item 12>

<item 13>
Manchester United F.C.
Non-League ( tiers 5 -- 11 ) 5 None 6 Curzon Ashton F.C. United of Manchester Salford City Stockport County 7 Altrincham Ashton United Stalybridge Celtic 8
Atherton Collieries Droylsden Hyde United Mossley Radcliffe Borough Ramsbottom United Trafford 9 Abbey Hey Ashton Athletic Irlam Maine Road West Didsbury &
Chorlton 10 Atherton Laburnum Rovers Chadderton Cheadle Town Daisy Hill Prestwich Heys Stockport Town 11 Ashton Town Eagley Wythenshawe Amateurs Competitions
Manchester Premier Cup Manchester Senior Cup Venues Boundary Park Bower Fold Broadhurst Park Butcher 's Arms Ground City of Manchester Stadium DW Stadium
Edgeley Park Ewen Fields Gigg Lane Macron Stadium Moss Lane Old Trafford Spotland Stadium Other topics Manchester derby Laureus World Sports Award for Team of
the Year winners 2000 : Manchester United F.C.
</item 13>

<item 14>
Manchester United F.C.
Some expansion took place in 1887 , and in 1891 , Newton Heath used its minimal financial reserves to purchase two grandstands , each able to hold 1,000
spectators . Although attendances were not recorded for many of the earliest matches at North Road , the highest documented attendance was approximately 15,000
for a First Division match against Sunderland on 4 March 1893 . A similar attendance was also recorded for a friendly match against Gorton Villa on 5 September
1889 . In June 1893 , after the club was evicted from North Road by its owners , Manchester Deans and Canons , who felt it was inappropriate for the club to
charge an entry fee to the ground , secretary A.H. Albut procured the use of the Bank Street ground in Clayton . It initially had no stands , by the start of
the 1893 -- 94 season , two had been built ; one spanning the full length of the pitch on one side and the other behind the goal at the `` Bradford end '' . At
the opposite end , the `` Clayton end '' , the ground had been `` built up , thousands thus being provided for '' .
</item 14>

<item 15>
Manchester United F.C.
The club has the third highest social media following in the world among sports teams ( after Barcelona and Real Madrid ) , with over 71 million Facebook fans
as of September 2016 . A 2014 study showed that Manchester United had the loudest fans in the Premier League . Supporters are represented by two independent
bodies ; the Independent Manchester United Supporters ' Association ( IMUSA ) , which maintains close links to the club through the MUFC Fans Forum , and the
Manchester United Supporters ' Trust ( MUST ) . After the Glazer family 's takeover in 2005 , a group of fans formed a splinter club , F.C. United of Manchester
. The West Stand of Old Trafford -- the `` Stretford End '' -- is the home end and the traditional source of the club 's most vocal support . Rivalries Main
articles : Arsenal F.C. -- Manchester United F.C. rivalry , Manchester derby , Liverpool F.C. -- Manchester United F.C. rivalry , and Leeds United F.C. --
Manchester United F.C.
</item 15>

<item 16>
Manchester United F.C.
Bombing in the Second World War destroyed much of the stadium ; the central tunnel in the South Stand was all that remained of that quarter . After the war ,
the club received compensation from the War Damage Commission in the amount of £ 22,278 . While reconstruction took place , the team played its `` home '' games
at Manchester City 's Maine Road ground ; Manchester United was charged £ 5,000 per year , plus a nominal percentage of gate receipts . Later improvements
included the addition of roofs , first to the Stretford End and then to the North and East Stands . The roofs were supported by pillars that obstructed many
fans ' views , and they were eventually replaced with a cantilevered structure . The Stretford End was the last stand to receive a cantilevered roof , completed
in time for the 1993 -- 94 season . First used on 25 March 1957 and costing £ 40,000 , four 180 - foot ( 55 m ) pylons were erected , each housing 54 individual
floodlights .
</item 16>

<item 17>
Manchester United F.C.
In Fort , Rodney ; Fizel , John . International Sports Economics Comparisons . Westport , CT : Praeger Publishers . ISBN 0 - 275 - 98032 - 4 . Dunning , Eric (
1999 ) . Sport Matters : Sociological Studies of Sport , Violence and Civilisation . London : Routledge . ISBN 978 - 0 - 415 - 09378 - 1 . Hamil , Sean ( 2008 )
. `` Case 9 : Manchester United : the Commercial Development of a Global Football Brand '' . In Chadwick , Simon ; Arth , Dave . International Cases in the
Business of Sport . Oxford : Butterworth - Heinemann . ISBN 978 - 0 - 7506 - 8543 - 6 . Inglis , Simon ( 1996 ) ( 1985 ) . Football Grounds of Britain ( 3rd ed
. ) . London : CollinsWillow . ISBN 0 - 00 - 218426 - 5 . James , Gary ( 2008 ) . Manchester : A Football History .
</item 17>

<item 18>
Manchester United F.C.
on BBC Sport : Club news -- Recent results and fixtures Manchester United at Sky Sports Manchester United at Premier League Manchester United Football Club
Players Managers Reserves & Academy Records & statistics Current season History 1878 -- 1945 1945 -- 1969 1969 -- 1986 1986 -- 2013 Seasons Europe Munich air
disaster Munich air disaster Busby Babes United Home stadium North Road ( 1878 -- 1893 ) Bank Street ( 1893 -- 1910 ) Old Trafford ( 1910 -- present ) Stretford
End Sir Matt Busby Way Training ground The Cliff Trafford Training Centre Players 100 + appearances 25 -- 99 appearances 1 -- 24 appearances Sir Matt Busby
Player of the Year Rivalries League record by opponent Manchester derby Liverpool rivalry Leeds United rivalry Arsenal rivalry Supporters Independent Manchester
United Supporters Association Manchester United Supporters ' Trust Red Army Media MUTV MU Radio Inside United Red Issue Red News Related articles Fergie 's
Fledglings United Trinity F.C. United of Manchester Glazer ownership Mascots 1915 British football betting scandal Railway station The Class of ' 92 Book :
Manchester United F.C. Category : Manchester United F.C. Portal
</item 18>

<item 19>
Manchester United F.C.
Kit evolution 1879 -- 1880 , 1896 -- 1902 1880 -- 1887 1887 -- 1893 1893 -- 1894 1894 -- 1896 1902 -- 1920 , 1921 -- 1922 , 1927 -- 1934 , 1934 -- 1960 , 1971
-- present 1920 -- 1921 , 1963 -- 1971 1922 -- 1927 1934 1960 -- 1963 ( 1997 -- present ) Notes ^ Since 1997 this combination is primarily used in domestic
competitions and friendlies . ^ Since 1997 this combination is primarily used in European and international competitions . Grounds Old Trafford after its
expansion completed in 2006 Newton Heath initially played on a field on North Road , close to the railway yard ; the original capacity was about 12,000 , but
club officials deemed the facilities inadequate for a club hoping to join The Football League .
</item 19>

<item 20>
Manchester United F.C.
wikipedia.org/w/index.php?title=Manchester_United_F.C.&oldid=838521139 '' Categories : Manchester United F.C. 1878 establishments in England Association
football clubs established in 1878 Association football clubs established in 1902 Companies established in 1878 Companies formerly listed on the London Stock
Exchange Companies listed on the New York Stock Exchange FA Cup winners Football clubs in England Football clubs in Trafford EFL Cup winners Former Football
League clubs G - 14 clubs Laureus World Sports Awards winners Premier League clubs Publicly traded sports companies Sport in Manchester UEFA Champions League
winning clubs UEFA Europa League winning clubs Hidden categories : Pages containing links to subscription - only content Wikipedia indefinitely move - protected
pages Wikipedia indefinitely semi-protected biographies of living people Use British English from August 2011 Use dmy dates from September 2017 Pages using
deprecated image syntax Football team templates which use short name parameter Articles containing potentially dated statements from 2017 All articles
containing potentially dated statements Articles with Arabic - language external links Articles with Chinese - language external links Articles with French -
language external links Articles with Japanese - language external links Articles with Korean - language external links Articles with Spanish - language
external links Wikipedia articles with VIAF identifiers
</item 20>
=== END ITEM id=a9c45e4e14d14fba ===

=== ITEM id=03fc194e4cc1515c ===
Gold sentences and facts:
Sentence 0: Coordinates : 90 ° N 0 ° W ﻿ / ﻿ 90 ° N - 0 ° E ﻿ / 90 ; - 0
  Fact 0.0: The coordinates are listed as 90 degrees N, 0 degrees W.
  Fact 0.1: The coordinates are listed as 90 degrees N, 0 degrees E.
  Fact 0.2: The coordinates are listed as 90, -0.
Sentence 1: The North Pole is the northernmost point on the Earth , lying diametrically opposite the South Pole . It defines geodetic latitude 90 ° North , as well as the direction of true north . At the North Pole all directions point south ; all lines of longitude converge there , so its longitude can be defined as any degree value . Along tight latitude circles , counterclockwise is east and clockwise is west . The North Pole is at the center of the Northern Hemisphere .
  Fact 1.0: The North Pole is the northernmost point on the Earth.
  Fact 1.1: The North Pole lies diametrically opposite the South Pole.
  Fact 1.2: The North Pole defines geodetic latitude 90 degrees North.
  Fact 1.3: The North Pole defines the direction of true north.
  Fact 1.4: At the North Pole all directions point south.
  Fact 1.5: At the North Pole all lines of longitude converge.
  Fact 1.6: The longitude of the North Pole can be defined as any degree value.
  Fact 1.7: Along tight latitude circles, counterclockwise is east.
  Fact 1.8: Along tight latitude circles, clockwise is west.
  Fact 1.9: The North Pole is at the center of the Northern Hemisphere.

Retrieved items:
<item 1>
North Pole
The direction of the Earth 's axial tilt , as well as its angle relative to the plane of the Earth 's orbit around the sun , remains very nearly constant over
the course of a year ( both change very slowly over long time periods ) . At northern midsummer the North Pole is facing towards the sun to its maximum extent .
As the year progresses and the Earth moves around the sun , the North Pole gradually turns away from the sun until at midwinter it is facing away from the Sun
to its maximum extent . A similar sequence is observed at the South Pole , with a six - month time difference . Time ( edit ) In most places on Earth , local
time is determined by longitude , such that the time of day is more - or-less synchronised to the position of the sun in the sky ( for example , at midday the
sun is roughly at its highest ) . This line of reasoning fails at the North Pole , where the sun rises and sets only once per year , and all lines of longitude
, and hence all time zones , converge . There is no permanent human presence at the North Pole and no particular time zone has been assigned .
</item 1>

<item 2>
South Pole
The geographic coordinates of the South Pole are usually given simply as 90 ° S , since its longitude is geometrically undefined and irrelevant . When a
longitude is desired , it may be given as 0 ° . At the South Pole , all directions face north . For this reason , directions at the Pole are given relative to
`` grid north '' , which points northwards along the prime meridian . Along tight latitude circles , clockwise is east , and counterclockwise is west , opposite
to the North Pole . The Geographic South Pole is located on the continent of Antarctica ( although this has not been the case for all of Earth 's history
because of continental drift ) . It sits atop a featureless , barren , windswept and icy plateau at an altitude of 2,835 metres ( 9,301 ft ) above sea level ,
and is located about 1,300 km ( 800 mi ) from the nearest open sea at Bay of Whales . The ice is estimated to be about 2,700 metres ( 9,000 ft ) thick at the
Pole , so the land surface under the ice sheet is actually near sea level .
</item 2>

<item 3>
Earth's magnetic field
The North geomagnetic pole , located near Greenland in the northern hemisphere , is actually the south pole of the Earth 's magnetic field , and the South
geomagnetic pole is the north pole . The magnetic field is generated by electric currents due to the motion of convection currents of molten iron in the Earth
's outer core driven by heat escaping from the core , a natural process called a geodynamo . While the North and South magnetic poles are usually located near
the geographic poles , they can wander widely over geological time scales , but sufficiently slowly for ordinary compasses to remain useful for navigation .
However , at irregular intervals averaging several hundred thousand years , the Earth 's field reverses and the North and South Magnetic Poles relatively
abruptly switch places . These reversals of the geomagnetic poles leave a record in rocks that are of value to paleomagnetists in calculating geomagnetic fields
in the past . Such information in turn is helpful in studying the motions of continents and ocean floors in the process of plate tectonics . The magnetosphere
is the region above the ionosphere that is defined by the extent of the Earth 's magnetic field in space .
</item 3>

<item 4>
North Pole
Owing to its remoteness , the Pole is sometimes identified with a mysterious mountain of ancient Iranian tradition called Mount Qaf ( Jabal Qaf ) , the ``
farthest point of the earth '' . According to certain authors , the Jabal Qaf of Muslim cosmology is a version of Rupes Nigra , a mountain whose ascent , like
Dante 's climbing of the Mountain of Purgatory , represents the pilgrim 's progress through spiritual states . In Iranian theosophy , the heavenly Pole , the
focal point of the spiritual ascent , acts as a magnet to draw beings to its `` palaces ablaze with immaterial matter . '' See also ( edit ) Arctic portal
Arctic cooperation and politics Arctic Council Biome Celestial pole Ecliptic pole Inuit Circumpolar Council North Pole , Alaska Polaris Poles of astronomical
bodies Willem Barentsz Notes ( edit ) A.
</item 4>

<item 5>
North Pole
This claim has not been relinquished , but was not consistently pressed until 2013 . Cultural associations ( edit ) In some children 's Western cultures , the
geographic North Pole is described as the location of Santa Claus ' workshop and residence , although the depictions have been inconsistent between the
geographic and magnetic North Pole . Canada Post has assigned postal code H0H 0H0 to the North Pole ( referring to Santa 's traditional exclamation of `` Ho ho
ho ! '' ) . This association reflects an age - old esoteric mythology of Hyperborea that posits the North Pole , the otherworldly world - axis , as the abode of
God and superhuman beings . The popular figure of the pole - dwelling Santa Claus thus functions as an archetype of spiritual purity and transcendence . As
Henry Corbin has documented , the North Pole plays a key part in the cultural worldview of Sufism and Iranian mysticism . `` The Orient sought by the mystic ,
the Orient that can not be located on our maps , is in the direction of the north , beyond the north . ''
</item 5>

<item 6>
South Pole
The Geographic South Pole is distinct from the South Magnetic Pole , the position of which is defined based on the Earth 's magnetic field . The South Pole is
at the center of the Southern Hemisphere . Contents ( hide ) 1 Geography 1.1 Ceremonial South Pole 1.2 Historic monuments 2 Exploration 2.1 Pre-1900 2.2 1900 --
1950 2.3 1950 -- present 3 Climate and day and night 4 Time 5 Flora and fauna 6 See also 7 References 8 External links Geography ( edit ) The Ceremonial South
Pole in 1998 . The Ceremonial South Pole as of February 2008 . For most purposes , the Geographic South Pole is defined as the southern point of the two points
where the Earth 's axis of rotation intersects its surface ( the other being the Geographic North Pole ) . However , the Earth 's axis of rotation is actually
subject to very small `` wobbles '' ( polar motion ) , so this definition is not adequate for very precise work .
</item 6>

<item 7>
North Pole
^ Data is from a Greenlandic Weather Station at 83 ° 38 ′ N 033 ° 22 ′ W ﻿ / ﻿ 83.633 ° N 33.367 ° W ﻿ / 83.633 ; - 33.367 ﻿ ( Greenlandic Weather Station )
located 709 km ( 441 mi ) from the North Pole . References ( edit ) Jump up ^ Black , Richard ( 8 April 2001 ) . New warning on Arctic sea ice melt . BBC Jump
up ^ Ljunggren , David ( 5 March 2009 ) . Arctic summer ice could vanish by 2013 : expert . Reuters Jump up ^ Russian sub plants flag at North Pole , Reuters ,
2 August 2007 Jump up ^ Андерсон , Уильям Роберт ( 1965 ) . `` '' Наутилус '' у Северного полюса `` . Воениздат . Retrieved 12 January 2012 . Jump up ^ Mouton ,
M.W. ( 1968 ) . The International Regime of the Polar Regions .
</item 7>

<item 8>
North Pole
There is no permanent human presence at the North Pole and no particular time zone has been assigned . Polar expeditions may use any time zone that is
convenient , such as Greenwich Mean Time , or the time zone of the country from which they departed . Climate ( edit ) Arctic ice shrinkages of 2007 compared to
2005 and also compared to the 1979 -- 2000 average . Main article : Climate of the Arctic See also : Climate change in the Arctic The North Pole is
substantially warmer than the South Pole because it lies at sea level in the middle of an ocean ( which acts as a reservoir of heat ) , rather than at altitude
on a continental land mass . Despite being an ice cap , it shares some characteristics with a tundra climate ( ETf ) due to the July and August temperatures
peaking just above freezing . Winter temperatures at the North Pole can range from about − 50 to − 13 ° C ( − 58 to 9 ° F ) , averaging around − 31 ° C ( − 24 °
F ) .
</item 8>

<item 9>
South Pole
The polar ice sheet is moving at a rate of roughly 10 metres per year in a direction between 37 ° and 40 ° west of grid north , down towards the Weddell Sea .
Therefore , the position of the station and other artificial features relative to the geographic pole gradually shift over time . The Geographic South Pole is
marked by a stake in the ice alongside a small sign ; these are repositioned each year in a ceremony on New Year 's Day to compensate for the movement of the
ice . The sign records the respective dates that Roald Amundsen and Robert F. Scott reached the Pole , followed by a short quotation from each man , and gives
the elevation as `` 9,301 FT . '' . A new marker stake is designed and fabricated each year by staff at the site . Ceremonial South Pole ( edit ) The Ceremonial
South Pole is an area set aside for photo opportunities at the South Pole Station . It is located some meters from the Geographic South Pole , and consists of a
metallic sphere on a short bamboo pole , surrounded by the flags of the original Antarctic Treaty signatory states .
</item 9>

<item 10>
North Pole
Finding the North Pole . The Lyons press . ISBN 1 - 59228 - 072 - 2 . CS1 maint : Multiple names : authors list ( link ) Pal , Christopher ( 2002 ) . The Oddest
Place on Earth : Rediscovering the North Pole . Writer 's Showcase . ISBN 0 - 595 - 21454 - 1 . Fairfield , William ( 1885 ) . Paradise Found a Cradle of the
Human Race at the North Pole a Study of the Prehistoric World . Houghton , Mifflin . ISBN 0 - 665 - 37759 - 2 . External links ( edit ) Wikimedia Commons has
media related to North Pole . Arctic Council The Northern Forum North Pole Web Cam FAQ on the Arctic and the North Pole Daylight , Darkness and Changing of the
Seasons at the North Pole Video of the Nuclear Icebreaker Yamal visiting the North Pole in 2001 Polar Discovery : North Pole Observatory Expedition Polar
exploration Arctic Ocean History Expeditions Research stations Farthest North North Pole Barentsz Hudson Marmaduke Carolus Parry North Magnetic Pole J. Ross
J.C.
</item 10>

<item 11>
North Pole
The wandering has several periodic components and an irregular component . The component with a period of about 435 days is identified with the eight - month
wandering predicted by Euler and is now called the Chandler wobble after its discoverer . The exact point of intersection of the Earth 's axis and the Earth 's
surface , at any given moment , is called the `` instantaneous pole '' , but because of the `` wobble '' this can not be used as a definition of a fixed North
Pole ( or South Pole ) when metre - scale precision is required . It is desirable to tie the system of Earth coordinates ( latitude , longitude , and elevations
or orography ) to fixed landforms . Of course , given plate tectonics and isostasy , there is no system in which all geographic features are fixed . Yet the
International Earth Rotation and Reference Systems Service and the International Astronomical Union have defined a framework called the International
Terrestrial Reference System .
</item 11>

<item 12>
North Pole
org/w/index.php?title=North_Pole&oldid=837303813 '' Categories : Extreme points of Earth Northern Canada Navigation Polar regions of the Earth Geography of the
Arctic Hidden categories : Webarchive template wayback links Articles with Russian - language external links CS1 maint : Uses authors parameter Wikipedia
indefinitely move - protected pages Use dmy dates from March 2015 Coordinates on Wikidata All articles lacking reliable references Articles lacking reliable
references from March 2016 All articles with unsourced statements Articles with unsourced statements from January 2017 Articles with unsourced statements from
December 2014 CS1 maint : Multiple names : authors list Wikipedia articles with VIAF identifiers Wikipedia articles with GND identifiers Talk Navigation
Contents About Wikipedia Wikivoyage Acèh Afrikaans Alemannisch አማርኛ Ænglisc Aragonés Asturianu Azərbaycanca تۆرکجه বাংলা Bân - lâm - gú Башҡортса Беларуская
Беларуская ( тарашкевіца ) ‎ Български Boarisch
</item 12>

<item 13>
Earth's magnetic field
The two poles wander independently of each other and are not directly opposite each other on the globe . They can migrate rapidly : movements of up to 40
kilometres ( 25 mi ) per year have been observed for the North Magnetic Pole . Over the last 180 years , the North Magnetic Pole has been migrating
northwestward , from Cape Adelaide in the Boothia Peninsula in 1831 to 600 kilometres ( 370 mi ) from Resolute Bay in 2001 . The magnetic equator is the line
where the inclination is zero ( the magnetic field is horizontal ) . The global definition of the Earth 's field is based on a mathematical model . If a line is
drawn through the center of the Earth , parallel to the moment of the best - fitting magnetic dipole , the two positions where it intersects the Earth 's
surface are called the North and South geomagnetic poles . If the Earth 's magnetic field were perfectly dipolar , the geomagnetic poles and magnetic dip poles
would coincide and compasses would point towards them . However , the Earth 's field has a significant non-dipolar contribution , so the poles do not coincide
and compasses do not generally point at either .
</item 13>

<item 14>
North Pole
The sea depth at the North Pole has been measured at 4,261 m ( 13,980 ft ) by the Russian Mir submersible in 2007 and at 4,087 m ( 13,410 ft ) by USS Nautilus
in 1958 . The nearest land is usually said to be Kaffeklubben Island , off the northern coast of Greenland about 700 km ( 430 mi ) away , though some perhaps
semi permanent gravel banks lie slightly closer . The nearest permanently inhabited place is Alert in the Qikiqtaaluk Region , Nunavut , Canada , which is
located 817 km ( 508 mi ) from the Pole . Contents ( hide ) 1 Precise definition 2 Exploration 2.1 Pre-1900 2.2 1900 -- 40 2.3 1940 -- 2000 2.4 21st century
2.4. 1 2007 descent to the North Pole seabed 2.4. 2 MLAE 2009 Expedition 2.4.
</item 14>

<item 15>
North Pole
North Pole - wikipedia North Pole Jump to : navigation , search For other uses , see North Pole ( disambiguation ) . Not to be confused with North Magnetic Pole
. Coordinates : 90 ° N 0 ° W ﻿ / ﻿ 90 ° N - 0 ° E ﻿ / 90 ; - 0 An azimuthal projection showing the Arctic Ocean and the North Pole . The map also shows the 75th
parallel north and 60th parallel north . Sea ice at the North Pole in 2006 The North Pole , also known as the Geographic North Pole or Terrestrial North Pole ,
is ( subject to the caveats explained below ) defined as the point in the Northern Hemisphere where the Earth 's axis of rotation meets its surface . The North
Pole is the northernmost point on the Earth , lying diametrically opposite the South Pole . It defines geodetic latitude 90 ° North , as well as the direction
of true north . At the North Pole all directions point south ; all lines of longitude converge there , so its longitude can be defined as any degree value .
Along tight latitude circles , counterclockwise is east and clockwise is west .
</item 15>

<item 16>
North Pole
2 MLAE 2009 Expedition 2.4. 3 MLAE 2013 Expedition 3 Day and night 4 Time 5 Climate 6 Flora and fauna 7 Territorial claims to the North Pole and Arctic regions
8 Cultural associations 9 See also 10 Notes 11 References 12 Further reading 13 External links Precise definition ( edit ) See also : Polar motion The Earth 's
axis of rotation -- and hence the position of the North Pole -- was commonly believed to be fixed ( relative to the surface of the Earth ) until , in the 18th
century , the mathematician Leonhard Euler predicted that the axis might `` wobble '' slightly . Around the beginning of the 20th century astronomers noticed a
small apparent `` variation of latitude , '' as determined for a fixed point on Earth from the observation of stars . Part of this variation could be attributed
to a wandering of the Pole across the Earth 's surface , by a range of a few metres . The wandering has several periodic components and an irregular component .
</item 16>

<item 17>
North Pole
Along tight latitude circles , counterclockwise is east and clockwise is west . The North Pole is at the center of the Northern Hemisphere . While the South
Pole lies on a continental land mass , the North Pole is located in the middle of the Arctic Ocean amid waters that are almost permanently covered with
constantly shifting sea ice . This makes it impractical to construct a permanent station at the North Pole ( unlike the South Pole ) . However , the Soviet
Union , and later Russia , constructed a number of manned drifting stations on a generally annual basis since 1937 , some of which have passed over or very
close to the Pole . Since 2002 , the Russians have also annually established a base , Barneo , close to the Pole . This operates for a few weeks during early
spring . Studies in the 2000s predicted that the North Pole may become seasonally ice - free because of Arctic ice shrinkage , with timescales varying from 2016
to the late 21st century or later .
</item 17>

<item 18>
South Pole
South Pole - wikipedia South Pole Jump to : navigation , search This article is about the Geographic South Pole . For other uses , see South Pole (
disambiguation ) . Coordinates : 90 ° S 180 ° E ﻿ / ﻿ 90 ° S 180 ° E ﻿ / - 90 ; 180 The Geographic South Pole . ( The flag used on the flagpole is
interchangeable . ) Image taken by NASA showing Antarctica and the South Pole in 2005 . South Geographic Pole South Magnetic Pole ( 2007 ) South Geomagnetic
Pole ( 2005 ) South Pole of Inaccessibility The South Pole , also known as the Geographic South Pole or Terrestrial South Pole , is one of the two points where
the Earth 's axis of rotation intersects its surface . It is the southernmost point on the surface of the Earth and lies on the opposite side of the Earth from
the North Pole . Situated on the continent of Antarctica , it is the site of the United States Amundsen -- Scott South Pole Station , which was established in
1956 and has been permanently staffed since that year .
</item 18>

<item 19>
North Pole
The vehicles reached the Pole on 6 April and then continued to the Canadian coast . The coast was reached on 30 April 2013 ( 83 ° 08N , 075 ° 59W Ward Hant
Island ) , and on 5 May 2013 the expedition finished in Resolute Bay , NU . The way between the Russian borderland ( Machtovyi Island of the Severnaya Zemlya
Archipelago , 80 ° 15N , 097 ° 27E ) and the Canadian coast ( Ward Hant Island , 83 ° 08N , 075 ° 59W ) took 55 days ; it was ~ 2300 km across drifting ice and
about 4000 km in total . The expedition was totally self - dependent and used no external supplies . The expedition was supported by the Russian Geographical
Society . Day and night ( edit ) The sun at the North Pole is continuously above the horizon during the summer and continuously below the horizon during the
winter .
</item 19>

<item 20>
North Pole
Exploration ( edit ) See also : Arctic exploration , Farthest North , List of Arctic expeditions , and List of firsts in the Geographic North Pole Pre-1900 (
edit ) Gerardus Mercator 's map of the North Pole from 1595 C.G. Zorgdragers map of the North Pole from 1720 As early as the 16th century , many prominent
people correctly believed that the North Pole was in a sea , which in the 19th century was called the Polynya or Open Polar Sea . It was therefore hoped that
passage could be found through ice floes at favorable times of the year . Several expeditions set out to find the way , generally with whaling ships , already
commonly used in the cold northern latitudes . One of the earliest expeditions to set out with the explicit intention of reaching the North Pole was that of
British naval officer William Edward Parry , who in 1827 reached latitude 82 ° 45 ′ North . In 1871 the Polaris expedition , a US attempt on the Pole led by
Charles Francis Hall , ended in disaster .
</item 20>
=== END ITEM id=03fc194e4cc1515c ===

=== ITEM id=431cac1b4e0a8c09 ===
Gold sentences and facts:
Sentence 0: Bay of Montevideo
  Fact 0.0: Bay of Montevideo

Retrieved items:
<item 1>
FIFA World Cup hosts
Retrieved 15 March 2018 . Jump up ^ ElPais . `` Valdez : `` La candidatura original es Uruguay - Argentina '' `` . Retrieved 15 March 2018 . Jump up ^ Barreiro
, Ramiro ( 2 September 2017 ) . `` Messi y Suárez apadrinan el Mundial Uruguay Argentina 2030 '' . EL PAÍS . Retrieved 15 March 2018 . Jump up ^
https://www.thesun.co.uk/sport/football/4901830/england-amazingly-backed-by-germany-in-world-cup-2030-bid/ Jump up ^ `` Singapore Strong ' Host ' Candidate for
Joint 2034 World Cup Finals Bid , '' Today , ( 14 November 2017 ) ,
http://www.todayonline.com/sports/football/singapore-strong-host-candidate-joint-2034-world-cup-finals-bid Jump up ^ `` ASEAN mulling 2034 World Cup bid :
Myanmar '' . Retrieved 15 March 2018 . Jump up ^ hermes ( 6 July 2017 ) .
</item 1>

<item 2>
The excerpt contains Wikipedia page metadata for “Uvea,” followed by the category “Bodies of water of Uruguay.” That category has four subcategories—bays,
lakes, rivers, and springs—and lists Bay of Montevideo as its sole page. The pages include standard Wikipedia licensing, editing, and navigation information.
</item 2>

<item 3>
FIFA World Cup hosts
Before Uruguay and Argentina played out a goalless draw in Montevideo , FC Barcelona players Luis Suárez and Lionel Messi promoted the bid with commemorative
shirts . On 31 August 2017 , it was suggested Paraguay would join as a third host . CONMEBOL , the South American confederation , confirmed the joint three -
way bid in September 2017 . English FA vice chairman David Gill has proposed that his country could potentially bid for 2030 , provided that the bidding process
is made more transparent . `` England is one of few countries that could stage even a 48 - nation event in its entirety , while Football Association chief
executive Martin Glenn made it clear earlier this year bidding for 2030 was an option . '' In June 2017 , UEFA stated that `` it would support a pan-British bid
for 2030 or even a single bid from England . '' Moreover , a possible English bid for 2030 was also backed by the German Football Association . It is expected
that countries from `` South America ( CONMEBOL ) and Europe ( UEFA ) will likely to be in a bid competition for 2030 . ''
</item 3>

<item 4>
The text catalogs seas worldwide, including Pacific and Southern Ocean seas, plus landlocked seas. It outlines the Colorado River system: jurisdictions,
canyons, landscapes, tributaries, dams, reservoirs, aqueducts, canals, water projects, parks, and related agencies, agreements, and figures. It also lists
Southern Border Region communities, highlighting San Diego as a 1.3-million-person global city and naming nearby cities and towns by population.
</item 4>

<item 5>
Uruguay was chosen unopposed to host the inaugural 1930 World Cup after Hungary, the Netherlands, Sweden, Italy and Spain withdrew; the Congress ratified the
choice in Barcelona on 18 May 1929. Montevideo’s Estadio Centenario commemorated Uruguay’s constitutional centennial. Sweden’s withdrawal left Italy as host for
1934. World War II cancelled the planned 1942 Cup. Brazil was selected in 1946 for the 1950 tournament, initially scheduled for
</item 5>

<item 6>
The Pan-American Highway has disputed southern termini, including Puerto Montt, Quellón, and Ushuaia, and is interrupted by the Darién Gap. Through Mexico and
Central America it is called the Inter-American Highway; Mexico’s main route follows Federal Highway 85 from Nuevo Laredo to Mexico City, with border spurs
including Nogales, Ciudad Juárez, and others. Since 1966, the entire US Interstate system has been designated part of the Pan
</item 6>

<item 7>
Cuban War of Independence
) Jamaica ( 1655 ) Canary Islands ( 1657 ) Jamaica ( 1657 ) Jamaica ( 1658 ) North America ( 1702 -- 13 ) Chiloé ( 1712 ) Bahamas ( 1720 ) Banda Oriental ( 1735
-- 37 ) North America ( 1739 -- 48 ) Sacramento ( 1762 -- 63 ) Cuba ( 1762 ) Nicaragua ( 1762 ) Philippines ( 1762 ) Sacramento ( 1776 -- 77 ) North America (
1779 -- 83 ) Americas ( 1796 -- 1808 ) Río de la Plata ( 1806 -- 07 ) Ecuador ( 1809 ) Peru ( 1811 -- 24 ) Bolivia ( 1809 -- 25 ) Florida ( 1810 ) Paraguay (
1810 -- 11 ) Argentina ( 1810 -- 18 ) Mexico ( 1810 -- 21 ) Chile ( 1810 -- 26 ) El Salvador ( 1811 ) Uruguay ( 1811 ) Venezuela ( 1811 -- 23 ) Colombia ( 1815
-- 16 ) Colombia ( 1819 -- 20 ) Ecuador (
</item 7>

<item 8>
FIFA World Cup hosts
The original bid logo for the Uruguay - Argentina World Cup Bid . Confirmed 2030 bids : CONMEBOL : Uruguay / Argentina / Paraguay : Uruguay -- Argentina --
Paraguay 2030 FIFA World Cup bid Expressed interest in bidding : UEFA : England : England 2030 FIFA World Cup bid 2034 FIFA World Cup ( edit ) Main article :
2034 FIFA World Cup The first bid for the 2034 FIFA World Cup has been proposed as a collective bid by the members of the Association of Southeast Asian Nations
. The idea of a combined ASEAN bid had been mooted as early as January 2011 , when the Football Association of Singapore 's then - President , Zainudin Nordin ,
said in a statement that the proposal had been made at an ASEAN Foreign Ministers meeting . In 2013 , Nordin and Special Olympics Malaysia President , Datuk
Mohamed Feisol Hassan , recalled the idea for ASEAN to jointly host a World Cup . Under FIFA rules as of 2017 , the 2030 World Cup can not be held in Asia ( AFC
) as Asian Football Confederation members are excluded from the bidding following the selection of Qatar in 2022 .
</item 8>

<item 9>
Dead Sea
Peninsula Orinoco Delta South Tierra del Fuego Patagonia Pampas Pantanal Gran Chaco Chiquitano dry forests Valdes Peninsula West Andes Tropical Andes Wet Andes
Dry Andes Pariacaca mountain range Altiplano Atacama Desert Latin Hispanic American Cordillera Ring of Fire LAC Polar regions Antarctic Antarctic Peninsula East
Antarctica West Antarctica Eklund Islands Ecozone Extreme points Islands Arctic Arctic Alaska British Arctic Territories Canadian Arctic Archipelago Finnmark
Greenland Northern Canada Northwest Territories Nunavik Nunavut Russian Arctic Sakha Sápmi Yukon North American Arctic Earth 's oceans and seas Arctic Ocean
Amundsen Gulf Barents Sea Beaufort Sea Chukchi Sea East Siberian Sea Greenland Sea Gulf of Boothia Kara Sea Laptev Sea Lincoln Sea Prince Gustav Adolf Sea
Pechora Sea Queen Victoria Sea Wandel Sea White Sea Atlantic Ocean Adriatic Sea Aegean Sea Alboran Sea Archipelago Sea Argentine Sea Baffin Bay Balearic Sea
Baltic Sea Bay of Biscay Bay of Bothnia Bay of Campeche Bay of Fundy Black Sea Bothnian Sea Caribbean Sea Celtic Sea English Channel Foxe Basin Greenland Sea
Gulf of Bothnia Gulf of
</item 9>

<item 10>
The article surveys World Cup host selection and tournament history. Uruguay hosted and won the inaugural 1930 tournament; Italy hosted in 1934 and France in
1938. The 1942 and 1946 Cups were cancelled due to World War II. Hosts later included Brazil, Switzerland, Sweden, Chile, England, Mexico, West Germany,
Argentina, Spain, Italy, the United States, France, South Korea and Japan, Germany, South Africa, and Russia. Qatar hosted in
</item 10>

<item 11>
Foreign relations of Australia
From left to right : the Prime Minister 's wife Janette Howard , former US First Lady Laura Bush , Howard and Bush . See Australia -- United States relations
While Australia has emphasised its relationship with the United States since 1942 , as Britain 's influence in Asia declined . At the governmental level ,
United - States - Australia relations are formalised by the ANZUS treaty and the Australia - United States Free Trade Agreement . Uruguay See Australia --
Uruguay relations Australia is represented in Uruguay through its embassy in Buenos Aires ( Argentina ) and an honorary consulate in Montevideo . Uruguay has an
embassy in Canberra and a general consulate in Sydney . Australia and Uruguay share an interest in the Antarctic waters and the fisheries therein . Venezuela
Australia is represented in Venezuela through its embassy in Chile . Venezuela has an embassy in Canberra Bilateral trade is modest , in particular the mining
sectors of both countries .
</item 11>

<item 12>
FIFA World Cup hosts
Retrieved 14 January 2017 . Jump up ^ `` UEFA will ' fight ' for Europe 's right to host 2030 World Cup '' . Retrieved 2 June 2017 . ^ Jump up to : Molestia en
Uruguay por video de Conmebol ( in Spanish ) Jump up ^ ElPais . `` Chile no se rinde con ser sede '' ( in Spanish ) . Retrieved 15 March 2018 . Jump up ^ Dudko
, James ( 29 July 2017 ) . `` Argentina , Uruguay Announce Bid to Host 2030 FIFA World Cup '' . Bleacher Report . Turner Broadcasting System . Jump up ^ Gadd ,
Mick ( 1 September 2017 ) . `` Lionel Messi and Luis Suarez campaign for Uruguay and Argentina 's 2030 World Cup bid before 0 - 0 draw '' . Daily Mirror . Jump
up ^ `` Es oficial : Paraguay se suma a la candidatura de Argentina y Uruguay para el Mundial 2030 '' ( It 's official : Paraguay adds itself to the Argentina
and Uruguay bid ) ( in Spanish ) .
</item 12>

<item 13>
FIFA World Cup hosts
Under FIFA rules as of 2017 , the 2030 World Cup can not be held in Asia ( AFC ) because the Asian Football Confederation is excluded from the bidding following
the selection of Qatar in 2022 . Also in June 2017 , UEFA 's president Aleksander Čeferin stated that Europe ( UEFA ) will definitely fight for its right to
host the 2030 World Cup . The Uruguay -- Argentina bid would coincide with the centennial anniversary of the first FIFA World Cup final , and the bicentennial
of the first Constitution of Uruguay . The Uruguay - Argentina bid was officially confirmed on 29 July 2017 . Paraguay is aiming for joining the bid , but this
is not confirmed or discarded yet . The efforts for the inclusion of Paraguay in the bid caused discomfort in the Uruguayan Football Association , and Wilmar
Valdéz ( AUF president ) accused some insistence of the Conmebol although it is not official that Paraguay joins the event . Chile also wants to organize the
World Cup with Uruguay and Argentina . A joint bid was announced by the Argentine Football Association and the Uruguayan Football Association on 29 July 2017 .
</item 13>

<item 14>
Uvea
Uvea - wikipedia Uvea Jump to : navigation , search For the Pacific island and chiefdom in Wallis and Futuna , see Wallis ( island ) and Uvea ( Wallis and
Futuna ) . For the Pacific commune and island in New Caledonia , see Ouvéa and Ouvéa Island . This article needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( February 2014 ) ( Learn how and when to
remove this template message ) Uvea Horizontal section of the eyeball . The constituents of the uvea follow : iris labeled at top , ciliary body labeled at
upper right , and choroid labeled at center right . ) Details Identifiers Latin tunica vasculosa bulbi MeSH D014602 TA A15. 2.03. 001 FMA 58103 Anatomical
terminology ( edit on Wikidata ) The uvea ( / ˈjuːvɪə / ) ( Lat .
</item 14>

<item 15>
In Colombia, routes connect Medellín and Bogotá, continue south on Highway 25 to Ecuador, and link Bogotá with Venezuela via the Simón Bolívar Highway to
Guiria. Ecuador’s Highway 35 and Peru’s Highway 1 carry the route south. In Chile it branches toward Puerto Montt and Chiloé, or east to Buenos Aires;
extensions reach Ushuaia and Asunción. A ferry and roads connect Buenos Aires with Uruguay and Brazil.
</item 15>

<item 16>
The material is a broad, often repetitive and partly truncated geographic index covering world regions, landforms, oceans, seas, gulfs, islands, and political
territories, with extensive coverage of Africa, Asia, Europe, the Americas, Oceania, and polar regions. It also outlines the Colorado River system and related
projects, lists Southern Border communities, and describes the Cape of Good Hope’s location, history, and distinction from Cape Agulhas, Africa’s southernmost
point.
</item 16>

<item 17>
Pan-American Highway
Other branches probably exist across the center of South America . Almost all Pan-American sections in Gran Buenos Aires are modern and fast main highways West
Access to Buenos Aires Brazil and Uruguay ( edit ) A continuation of the Pan-American Highway to the Brazilian cities of São Paulo and Rio de Janeiro uses a
ferry from Buenos Aires to Colonia in Uruguay and Uruguay Highway 1 to Montevideo . Uruguay Highway 9 and Brazil Highway 471 route to near Pelotas , from where
Brazil Highway 116 leads to Brazilian main cities . Guyana , Suriname and French Guyana ( edit ) The highway does not have official segments to Belize , Guyana
, Suriname and French Guiana , nor to any of the island nations in the Americas . However , highways from Venezuela link to Brazilian Trans - Amazonian highway
that provides a southwest entrance to Guyana , route to the coast , and follow a coastal route through Suriname to French Guiana . West Indies section ( edit )
Plans have been discussed for including the West Indies in the Pan American Highway system . According to these , a system of ferries would be established to
connect terminal points of the highway .
</item 17>

<item 18>
Dead Sea
New Caledonia Solomon Islands ( archipelago ) Vanuatu Kula Gulf Australia Capital Country Eastern Australia Lake Eyre basin Murray -- Darling basin Northern
Australia Nullarbor Plain Outback Southern Australia Maralinga Sunraysia Great Victoria Desert Gulf of Carpentaria Gulf St Vincent Lefevre Peninsula Fleurieu
Peninsula Yorke Peninsula Eyre Peninsula Mornington Peninsula Bellarine Peninsula Mount Henry Peninsula Melanesia Islands Region Bismarck Archipelago Solomon
Islands Archipelago Fiji New Caledonia Papua New Guinea Vanuatu Micronesia Caroline Islands Federated States of Micronesia Palau Guam Kiribati Marshall Islands
Nauru Northern Mariana Islands Wake Island Polynesia Easter Island Hawaiian Islands Cook Islands French Polynesia Austral Islands Gambier Islands Marquesas
Islands Society Islands Tuamotu Kermadec Islands Mangareva Islands Samoa Tokelau Tonga Tuvalu Ring of Fire Regions of South America East Amazon basin Atlantic
Forest Caatinga Cerrado North Caribbean South America West Indies Los Llanos The Guianas Amazon basin Amazon rainforest Gulf of Paria Paria Peninsula Paraguaná
Peninsula Orinoco Delta South Tierra del Fuego Patagonia Pampas Pantanal Gran
</item 18>

<item 19>
The text is a long, repetitive catalog of seas, gulfs, bays, and channels grouped under the Arctic, Atlantic, Indian, Pacific, and Southern Oceans. It includes
regional waters worldwide—from the Mediterranean, Caribbean, and Baltic to the South China, Coral, and Ross seas—and lists the landlocked Aral and Caspian seas.
The Dead Sea and Salton Sea also appear. Some entries and labels, including “Ring of Fire” and “Sub-Saharan Africa,” seem unrelated
</item 19>

<item 20>
Category:Bodies of water of Uruguay
Category : Bodies of water of Uruguay - wikipedia Help Category : Bodies of water of Uruguay Jump to : navigation , search Wikimedia Commons has media related
to Bodies of water in Uruguay . This category has the following 4 subcategories , out of 4 total . ► Bays of Uruguay ‎ ( 1 P ) ► Lakes of Uruguay ‎ ( 5 P ) ►
Rivers of Uruguay ‎ ( 2 C , 35 P ) ► Springs of Uruguay ‎ ( 1 P ) Pages in category `` Bodies of water of Uruguay '' This category contains only the following
page . This list may not reflect recent changes ( learn more ) . Bay of Montevideo Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Category:Bodies_of_water_of_Uruguay&oldid=756422847 '' Categories : Landforms of Uruguay Bodies of water by country
Water in Uruguay Bodies of water of South America by country Talk Help About Wikipedia Azərbaycanca Deutsch فارسی 한국어 Magyar Português Türkçe اردو Edit links
This page was last edited on 24 December 2016 , at 03 : 52 . About Wikipedia
</item 20>
=== END ITEM id=431cac1b4e0a8c09 ===
