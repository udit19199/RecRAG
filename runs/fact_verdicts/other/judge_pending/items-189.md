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

=== ITEM id=e28e83788eac34d5 ===
Gold sentences and facts:
Sentence 0: This article covers the professional life of George W. Bush , the 43rd President of the United States . Prior to his election as President in 2000 , Bush held numerous other positions , including being an oil executive , an owner of the Texas Rangers baseball team , and Governor of Texas . ( Also see Governorship of George W. Bush . )
  Fact 0.0: This article covers the professional life of George W. Bush.
  Fact 0.1: George W. Bush was the 43rd President of the United States.
  Fact 0.2: Bush was elected President in 2000.
  Fact 0.3: Before his election as President, Bush held numerous other positions.
  Fact 0.4: Bush was an oil executive.
  Fact 0.5: Bush was an owner of the Texas Rangers baseball team.
  Fact 0.6: Bush was Governor of Texas.
  Fact 0.7: The article Governorship of George W. Bush is a see-also reference.

Retrieved items:
<item 1>
Professional life of George W. Bush
In 1984 , Bush sold the company , hurt in the wake of the 1979 energy crisis , to Spectrum 7 , another Texas gas exploration firm . Under the terms of the sale
, Bush became CEO . Spectrum 7 lost revenue and was merged into Harken Energy Corporation in 1986 , with Bush becoming a director of Harken . Texas Rangers and
allegations of insider trading ( edit ) After working on his father 's successful 1988 presidential campaign , Bush learned from fellow Yale alumnus William
DeWitt , Jr. , that family friend Eddie Chiles wanted to sell the Texas Rangers baseball franchise along with the new sports stadium ; built on land acquired
under eminent domain law and built under funding financed through taxpayers ' funds backed by a bond issued for its debt . In April 1989 , Bush assembled a
group of investors from his father 's close friends , including fellow fraternity brother Roland W. Betts ; the group bought an 86 % share of the Rangers for
$75 million . Bush received a 2 % share by investing $606,302 , of which $500,000 was a bank loan .
</item 1>

<item 2>
2017 World Series
Sunshine Kids Darryl Kile Award Key personnel Owner : Jim Crane President : Reid Ryan General Manager : Jeff Luhnow Manager : A.J. Hinch World Series
Championships ( 1 ) 2017 League pennants ( 2 ) National League : 2005 American League : 2017 Division titles ( 8 ) NL West : 1980 1981 1986 NL Central : 1997
1998 1999 2001 AL West : 2017 Wild card titles ( 3 ) NL : 2004 2005 AL : 2015 Minors AAA : Fresno Grizzlies AA : Corpus Christi Hooks A Adv. : Buies Creek
Astros A : Quad Cities River Bandits Short A : Tri-City ValleyCats Rookie : GCL Astros Rivalries Texas Rangers Media TV AT&T SportsNet Southwest Radio Houston
Astros Radio Network Announcers Todd Kalas Geoff Blum Seasons ( 57 ) 1960s 1960 1961 1962 1963 1964 1965 1966 1967 1968 1969 1970s 1970 1971 1972 1973 1976
</item 2>

<item 3>
Professional life of George W. Bush
Bush and who had been a lawyer in James Baker 's firm , Baker Botts . The SEC 's general counsel at the time was James Doty , who had been appointed by
President H.W. Bush and as a lawyer in James Baker 's firm , Baker Botts had represented George W. Bush when arrangements were made to acquire the Texas Rangers
baseball franchise ( although Doty recused himself from the investigation . ) . With Baker Botts representing W. Bush , the Saudi BinLaden family and W. Bush 's
funding conduit James R. Bath , Doty was involved in the frivilous litigation campaign launched in the attempt to intimidate BinLaden middleman James R Bath 's
business partner ( ( Charles W. ( `` Bill '' ) White ) ) into cooperating with the attempted cover - up of secret BinLaden Family funding of W. Bush 's
campaigns and businesses . Bush 's own lawyer was Robert Jordan , who had been `` partners with both Doty and Breeden at Baker Botts and who later became George
W. Bush 's ambassador to Saudi Arabia '' .
</item 3>

<item 4>
Houston Astros
45s Based in Houston , Texas Franchise Expansion Draft History Seasons Records No - hitters Awards Players Managers Owners and executives First - round draft
picks Opening Day starting pitchers All articles Ballparks Colt Stadium Houston Astrodome Minute Maid Park Spring training : Geronimo Park Cocoa Expo Stadium
Osceola County Stadium The Ballpark of the Palm Beaches Lore 1980 NL West tie - breaker game Killer B 's 2015 AL Wild Card Game Houston Strong Culture AstroTurf
Orbit Crawford Boxes Tal 's Hill Continental League Houston Buffs Houston College Classic Ball Four ( Jim Bouton book ) The Bad News Bears in Breaking Training
Murder at the World Series Night Game `` The Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo ! '' Sunshine Kids Darryl Kile Award Key personnel Owner :
Jim Crane President : Reid Ryan General Manager : Jeff Luhnow Manager : A.J.
</item 4>

<item 5>
2017 World Series
Hinch Bench Coach 26 Alex Cora First Base Coach 48 Rich Dauer Third Base Coach 8 Gary Pettis Pitching Coach 56 Brent Strom Hitting Coach 39 Dave Hudgens
Assistant Hitting Coach 55 Alonzo Powell Bullpen Coach 52 Craig Bjornson Bullpen Catcher 85 Javier Bracamonte Bullpen Catcher 96 Carlos Muñoz Regular season
American League Division Series American League Championship Series Houston Astros Formerly the Houston Colt . 45s Based in Houston , Texas Franchise Expansion
Draft History Seasons Records No - hitters Awards Players Managers Owners and executives First - round draft picks Opening Day starting pitchers All articles
Ballparks Colt Stadium Houston Astrodome Minute Maid Park Spring training : Geronimo Park Cocoa Expo Stadium Osceola County Stadium The Ballpark of the Palm
Beaches Lore 1980 NL West tie - breaker game Killer B 's 2015 AL Wild Card Game Houston Strong Culture AstroTurf Orbit Crawford Boxes Tal 's Hill Continental
League Houston Buffs Houston College Classic Ball Four ( Jim Bouton book ) The Bad News Bears in Breaking Training Murder at the World Series Night Game `` The
Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo ! ''
</item 5>

<item 6>
2005 World Series
Cup Chronicle - Telegraph Cup Book : World Series Category : World Series Chicago White Sox Based in Chicago , Illinois Franchise History Seasons Owners and
executives Managers Players Opening Day starting pitchers first - round draft picks Broadcasters Team records Award winners No - hitters Ballparks South Side
Park Comiskey Park Guaranteed Rate Field Spring training : * Recreation Park Palm Springs Stadium Plant Field Al Lopez Field Payne Park Ed Smith Stadium Tucson
Electric Park Camelback Ranch Culture and lore 1994 bat burglary 2008 Blackout Game Andy the Clown Armour Square / Bridgeport Black Sox Scandal Curse of the
Black Sox Eight Men Out Field of Dreams Shoeless Joe ( novel ) Captain Stubby and the Buccaneers Disco Demolition Night `` Do n't Stop Believin ' '' Gene Honda
The Hitless Wonders `` Let 's Go ,
</item 6>

<item 7>
Professional life of George W. Bush
In House of Bush , House of Saud , Craig Unger notes that at the time of Bush 's sale , Harken Energy `` was expected to run out of money in just three days ''
( p. 123 ) . In a last - ditch attempt to save the company , Harken was advised by the endowment fund of Harvard University to spin off two of its lower -
performing divisions . `` According to a Harken memo , if the plan did not go through , the company had ' no other source of immediate financing . ' '' Bush had
already taken out a $500,000 loan and sought Harken 's general counsel for advice . The reply was explicit : `` The act of trading , particularly if close in
time to the receipt of the inside information , is strong evidence that the insider 's investment decision was based on the inside information ... the insider
should be advised not to sell '' . This memo was turned over by Bush 's attorney the day after the U.S. Securities and Exchange Commission ( SEC ) ruled that it
would not charge Bush with insider trading .
</item 7>

<item 8>
2005 World Series
2016 2017 2018 Houston Astros Formerly the Houston Colt . 45s Based in Houston , Texas Franchise Expansion Draft History Seasons Records No - hitters Awards
Players Managers Owners and executives First - round draft picks Opening Day starting pitchers All articles Ballparks Colt Stadium Houston Astrodome Minute Maid
Park Spring training : Geronimo Park Cocoa Expo Stadium Osceola County Stadium The Ballpark of the Palm Beaches Lore 1980 NL West tie - breaker game Killer B 's
2015 AL Wild Card Game Houston Strong Culture AstroTurf Orbit Crawford Boxes Tal 's Hill Continental League Houston Buffs Houston College Classic Ball Four (
Jim Bouton book ) The Bad News Bears in Breaking Training Murder at the World Series Night Game `` The Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo !
'' Sunshine Kids Darryl Kile Award Key personnel Owner : Jim Crane President : Reid Ryan General Manager : Jeff Luhnow Manager : A.J.
</item 8>

<item 9>
Professional life of George W. Bush
attorneys controversy Email controversy Judicial appointments Supreme Court controversies Cabinet Pardons Impeachment efforts Life Presidential library Early
life Military service controversy ( Killian documents controversy and authenticity issues ) Professional life Governorship of Texas Prairie Chapel Ranch Bush
compound Clinton Bush Haiti Fund Speeches Axis of evil Mission Accomplished State of the Union address 2002 2003 2005 2006 2007 2008 Elections United States
House of Representatives elections , 1978 Texas gubernatorial election 1994 1998 Presidential campaign 2000 Republican Party presidential primaries , 2000
Republican National Convention 2000 United States presidential election , 2000 Bush v. Gore United States presidential election , 2004 Public image Bushisms
Nicknames As the subject of books and films Fictionalized portrayals Miss Me Yet ? Books A Charge to Keep ( 1999 ) Decision Points ( 2010 ) 41 : A Portrait of
My Father ( 2014 ) Portraits of Courage ( 2017 ) Family Laura Bush ( wife ) Barbara Pierce Bush ( daughter ) Jenna Bush Hager ( daughter ) George H.W.
</item 9>

<item 10>
Professional life of George W. Bush
Against the advice of his counsel , Bush repaid the loan by selling $848,000 worth of stock in Harken Energy . Harken reported significant financial losses
within a year of this sale , triggering allegations of insider trading . On March 27 , 1992 , the Securities and Exchange Commission concluded that Bush had a
`` preexisting plan '' to sell , that Bush had a `` relatively limited role in Harken management '' , and that it had not seen evidence of insider trading . The
subsequent SEC investigation ended in 1992 with a memo stating `` it appears that Bush did not engage in illegal insider trading , '' but noted that the memo ``
must in no way be construed as indicating that the party has been exonerated or that no action may ultimately result '' . Critics allege that this decision was
strongly influenced by the makeup of the SEC at the time , which heavily favored Bush . The chairman at the time was Richard Breeden , a good friend of the Bush
family 's who had been nominated to the SEC by President George H.W. Bush and who had been a lawyer in James Baker 's firm , Baker Botts .
</item 10>

<item 11>
2005 World Series
2018 World Series 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Related programs ESPN Major League Baseball
Major League Baseball Game of the Week Sunday Night Baseball Commentators All - Star Game ALCS ALDS NLCS NLDS World Series Lore 1998 Major League Baseball home
run record chase Death of Osama bin Laden Grand Slam Single Tie - breaker games 1998 NL Wild Card Playoff 1999 NL Wild Card Playoff 2007 NL Wild Card Playoff
2008 AL Central Playoff 2009 AL Central Playoff 2013 AL Wild Card tie - breaker Divisional Series games The Flip Play `` The Bug Game '' Roy Halladay 's
postseason no - hitter `` The Illegal Slide Game '' `` The 53 - Minute 7th Inning '' World Series games The Last Night of the Yankee Dynasty Game 6 of the 2011
World Series Walk - off Obstruction Chicago Cubs Steve Bartman ( 2003 ) Curse of the Billy Goat New York Yankees Yankees -- Red Sox rivalry Curse of the
</item 11>

<item 12>
Houston Astros
1 Out of circulation , but not retired 3 Hall of Fame 3.1 Baseball Hall of Fame members 3.2 Ford C. Frick Award recipients 3.3 Texas Sports Hall of Fame 4
Current roster 5 Minor league affiliations 6 Radio and television 7 Mascots 8 References 9 External links Franchise history ( edit ) Major League Baseball comes
to Texas ( edit ) See also : Houston Buffaloes From 1888 until 1961 , Houston 's professional baseball club was the minor league Houston Buffaloes . Although
expansion from the National League eventually brought an MLB team to Texas in 1962 , Houston officials had been making efforts to do so for years prior . There
were four men chiefly responsible for bringing Major League Baseball to Houston : George Kirksey and Craig Cullinan , who had led a futile attempt to purchase
the St. Louis Cardinals in 1952 ; R.E. `` Bob '' Smith , a prominent oilman and real estate magnate in Houston who was brought in for his financial resources ;
and Judge Roy Hofheinz , a former Mayor of Houston and Harris County Judge who was recruited for his salesmanship and political style .
</item 12>

<item 13>
Houston Astros
Louis Browns ( 1902 -- 1953 ) Washington Senators I ( 1901 -- 1960 ) Washington Senators II ( 1961 -- 1971 ) Championship play List of champions Championship
Series Division Series Wild Card winners Related articles Designated hitter Professional baseball National League Organization Parent league : Major League
Baseball Partner league : American League Honorary president : Bill Giles Current teams East Atlanta Braves Miami Marlins New York Mets Philadelphia Phillies
Washington Nationals Central Chicago Cubs Cincinnati Reds Milwaukee Brewers Pittsburgh Pirates St. Louis Cardinals West Arizona Diamondbacks Colorado Rockies
Los Angeles Dodgers San Diego Padres San Francisco Giants Former , relocated , and disestablished teams 19th - century National League teams Boston Beaneaters /
Braves ( 1883 -- 1952 ) Milwaukee Braves ( 1953 -- 1965 ) Brooklyn Dodgers ( 1883 -- 1957 ) New York Giants ( 1883 -- 1957 ) Houston Colt .
</item 13>

<item 14>
Professional life of George W. Bush
Securities and Exchange Commission ( SEC ) ruled that it would not charge Bush with insider trading . On June 22 , Bush sold his 212,140 shares of stock anyway
for a net profit of $848,560 . The very next quarter , Harken announced losses of $23 million , which continued to the end of the year when the stock ``
plummeted from $4 to $1.25 '' . As President , Bush has refused to authorize the SEC to release its full report on the Harken investigation . When the Rangers
franchise was sold for $250 million in 1998 , at a total profit of $170 million , Bush personally received $14.9 million for his $600,000 investment . As
managing general partner of the Rangers , Bush assisted the team 's media relations and the construction of a new stadium . Many in Arlington protested that the
stadium was paid for with public funds , and when the stadium title was given to the Texas Rangers Organization , it effectively allowed Bush to cash out public
funds . His public role generated valuable goodwill and reinforced name recognition throughout Texas .
</item 14>

<item 15>
Professional life of George W. Bush
Jump up ^ `` CNN.com - White House defends Bush handling of stock sale - July 3 , 2002 '' . Jump up ^ `` Files : Bush Knew Firm 's Plight Before Stock Sale '' .
Washington Post . 2002 - 07 - 21 . Retrieved 2007 - 01 - 02 . Jump up ^ http://www.austinchronicle.com/issues/vol17/issue19/pols.bush.html Jump up ^ `` Team
Player - Texas - Joe Nick Patoski '' . Jump up ^ `` ESPN.com - Major League Baseball - Friday : Bush gets to know Texas '' . Jump up ^ `` Bush Was n't Always a
Front - Runner '' . Washington Post . 1999 - 10 - 17 . Retrieved 2007 - 04 - 07 .
</item 15>

<item 16>
Professional life of George W. Bush
Retrieved 2007 - 04 - 07 . ( hide ) George W. Bush 43rd President of the United States ( 2001 -- 2009 ) 46th Governor of Texas ( 1995 -- 2000 ) Born July 6 ,
1946 Presidency First inauguration Second inauguration First term Second term Domestic policy Legislation and programs Economic policy Foreign policy
International trips Bush Doctrine War in Afghanistan Iraq War Status of Forces Agreement Patriot Act No Child Left Behind Act Medicare Prescription Drug ,
Improvement , and Modernization Act USA Freedom Corps Department of Homeland Security Space policy Strategic Offensive Reductions Treaty `` War on Terror ''
President 's Council on Service and Civic Participation award Dismissal of U.S.
</item 16>

<item 17>
Houston Astros
In November 2010 , Drayton McLane announced that the Astros were being put up for sale . McLane stated that because the Astros were one of the few franchises in
Major League Baseball with only one family as the owners , he was planning his estate . McLane was 75 years old as of November 2011 . In March 2011 , local
Houston businessman Jim Crane emerged as the front - runner to purchase the franchise . In the 1980s , Crane founded an air freight business which later merged
with CEVA Logistics , and later founded Crane Capital Group . McLane and Crane had a previous handshake agreement for the franchise in 2008 , but Crane abruptly
changed his mind and broke off discussions . Crane also attempted to buy the Chicago Cubs in 2008 and the Texas Rangers during their 2010 bankruptcy auction .
Crane came under scrutiny because of previous allegations of discriminatory hiring practices regarding women and minorities , among other issues . This delayed
MLB 's approval process . During the summer of 2011 , a frustrated Crane hinted that the delays might threaten the deal .
</item 17>

<item 18>
Professional life of George W. Bush
His public role generated valuable goodwill and reinforced name recognition throughout Texas . Early political career ( edit ) After a United States National
Guard transfer in 1972 , he served as political director for an Alabama senate campaign . In 1978 , Bush ran for the U.S. House of Representatives but lost to
Kent Hance . Bush stressed his energy credentials and conservative values in the campaign . Hance , however , also held many conservative views , opposing gun
control and strict regulation ; he successfully portrayed Bush as out of touch with rural Texans . Hance later became a Republican and donated money to Bush 's
campaign for Governor of Texas in 1993 . See also ( edit ) George W. Bush -- main article George W. Bush presidential campaign , 2000 References ( edit ) Jump
up ^ http://www.publicintegrity.org/docs/harken/harken_doc5.pdf Jump up ^ `` White House Watch : Credibility problem '' . UPI. 17 July 2002 . Jump up ^
http://www.publicintegrity.org/docs/harken/harken_doc7.pdf Jump up ^ `` Washingtonpost.com : Bush Name Helps Fuel Oil Dealings '' .
</item 18>

<item 19>
Professional life of George W. Bush
Professional life of George W. Bush - wikipedia Professional life of George W. Bush Jump to : navigation , search George W. Bush This article covers the
professional life of George W. Bush , the 43rd President of the United States . Prior to his election as President in 2000 , Bush held numerous other positions
, including being an oil executive , an owner of the Texas Rangers baseball team , and Governor of Texas . ( Also see Governorship of George W. Bush . )
Contents ( hide ) 1 Business 1.1 Texas Rangers and allegations of insider trading 1.2 Early political career 2 See also 3 References Business ( edit ) Bush
began his industry career in 1979 , when he established Arbusto Energy , an oil and gas exploration company he financed with his education trust fund surplus
and money from other investors , including Dorothy Bush , Lewis Lehrman , William Henry Draper III , Bill Gammell , and James R. Bath , the last of whom
represented Salem bin Laden , a half - brother and cousin of Osama bin Laden .
</item 19>

<item 20>
Houston Astros
Faced with declining attendance at the Astrodome and the inability of management to obtain a new stadium , in the 1991 off - season Astros management announced
its intention to sell the team and move the franchise to the Washington , D.C. area . However , the move was not approved by other National League owners , thus
compelling the Astros to remain in Houston . Shortly thereafter , McMullen ( who also owned the NHL 's New Jersey Devils ) sold the team to Texas businessman
Drayton McLane in 1993 , who committed to keeping the team in Houston . Shortly after McLane 's arrival , which coincided with the maturation of Bagwell and
Biggio , the Astros began to show signs of consistent success . After finishing second in their division in 1994 ( in a strike year ) , 1995 , and 1996 , the
Astros won consecutive division titles in 1997 , 1998 , and 1999 . In the 1998 season , the Astros set a team record with 102 victories .
</item 20>
=== END ITEM id=e28e83788eac34d5 ===

=== ITEM id=ef047e789b8bb711 ===
Gold sentences and facts:
Sentence 0: `` What a Friend We Have in Jesus '' is a Christian hymn originally written by Joseph M. Scriven as a poem in 1855 to comfort his mother who was living in Ireland while he was in Canada . Scriven originally published the poem anonymously , and only received full credit for it in the 1880s . The tune to the hymn was composed by Charles Crozat Converse in 1868 . William Bolcom composed a setting of the hymn .
  Fact 0.0: "What a Friend We Have in Jesus" is a Christian hymn.
  Fact 0.1: The hymn "What a Friend We Have in Jesus" was originally written by Joseph M. Scriven as a poem in 1855.
  Fact 0.2: Joseph M. Scriven wrote the poem to comfort his mother.
  Fact 0.3: Joseph M. Scriven's mother was living in Ireland while he was in Canada.
  Fact 0.4: Joseph M. Scriven originally published the poem anonymously.
  Fact 0.5: Joseph M. Scriven only received full credit for the poem in the 1880s.
  Fact 0.6: The tune of the hymn "What a Friend We Have in Jesus" was composed by Charles Crozat Converse in 1868.
  Fact 0.7: William Bolcom composed a setting of the hymn "What a Friend We Have in Jesus".

Retrieved items:
<item 1>
Go Tell It on the Mountain (song)
Go Tell It on the Mountain ( song ) - wikipedia Go Tell It on the Mountain ( song ) Jump to : navigation , search Go Tell It on the Mountain by unknown Genre
Christmas , spiritual Language English Published 1909 `` Go Tell It on the Mountain '' is an African - American spiritual song , compiled by John Wesley Work ,
Jr. , dating back to at least 1865 , that has been sung and recorded by many gospel and secular performers . It is considered a Christmas carol because its
original lyrics celebrate the Nativity of Jesus : `` Go tell it on the mountain , over the hills and everywhere ; go tell it on the mountain , that Jesus Christ
is born . '' Recording artists ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to
reliable sources . Unsourced material may be challenged and removed .
</item 1>

<item 2>
What a Friend We Have in Jesus
The tune was in the labor protest movement due to its wide popularity . `` Dump the Bosses Off Your Backs '' ( words by John Brill ) was published in the IWW ``
Little Red Songbook '' and has been recorded by dozens of artists including Utah Phillips , Anne Feeney , and Joe Glazer . A Norwegian version was used in the
film Trollhunter . Published versions ( edit ) Rise Up Singing , page 98 The Lutheran Hymnal , hymn # 457 References ( edit ) Wikisource has original text
related to this article : What a Friend We Have in Jesus Jump up ^ `` What a Friend We Have in Jesus '' . Retrieved 2007 - 05 - 03 . Jump up ^ Polack , W.G. (
1941 ) . Handbook to the Lutheran Hymnal . St. Louis : Concordia . p. 323 . Jump up ^ `` Washington Phillips discography '' . wirz.de . Retrieved August 24 ,
2015 . Jump up ^ George Washington Phillips : Jesus Is My Friend at AllMusic .
</item 2>

<item 3>
What a Friend We Have in Jesus
`` Merciful '' ) , which is what it is best known by . In 1910 , Daisui Sugitani re-wrote the lyrics in Japanese and changed the title to `` Hoshi no Yo '' ( 星
の 界 , lit . `` World of Stars '' ) . Another version was written by Ryūkō Kawaji with the title `` Hoshi no Sekai '' ( 星 の 世界 , lit . `` World of Stars '' ) .
It is also known by the title `` Tsumitoga o Ninou '' ( つみ と が を に の う , lit . `` To Bear Sin '' ) . The hymn is popular at wedding ceremonies in Japan . In
Indonesia , the hymn is known as `` Yesus Kawan yang Sejati '' and is sung in Indonesian or Batak ( the indigenous language of North Sumatra ) in Manado ,
Maluccan , and Protestant churches ( around 6 % of the population ) .
</item 3>

<item 4>
Go Tell It on the Mountain (song)
Charles ( 1997 ) . God 's Long Summer . Princeton . p. 47 . ISBN 9780691130675 . Jump up ^ Whitburn , Joel ( 2008 ) . Hot Country Songs 1944 to 2008 . Record
Research , Inc. p. 241 . ISBN 0 - 89820 - 177 - 2 . Jump up ^ `` Firestone Your Favorite Christmas Music - Volume Three - 1964 '' . DLF Music Transfer. 2006 .
Christmas Christmas Eve Children 's Day Boxing Day Nochebuena Saint Nicholas Day St.
</item 4>

<item 5>
What a Friend We Have in Jesus
External links ( edit ) Piano score ( pdf ) at Timeless Truths Text , MIDI , and piano score for `` What a Friend We Have in Jesus '' at HymnSite.
</item 5>

<item 6>
What a Friend We Have in Jesus
In some settings , the lyrics have been matched to other tunes such as the Welsh `` Calon Lân '' ( originally wedded to the Welsh poem translated as `` A Pure
Heart '' ) . What a Friend We Have In Jesus Performed by the Onward Brass Band Problems playing this file ? See media help . Contents ( hide ) 1 Renditions 1.1
In Asia 2 In popular culture 3 Published versions 4 References 5 External links Renditions ( edit ) Washington Phillips , as `` Jesus Is My Friend '' ( 1928 ,
Columbia Records ) Bing Crosby ( 1951 , Beloved Hymns ) Rosemary Clooney ( 1959 , Hymns from the Heart , MGM Records ) Ella Fitzgerald with the Ralph Carmichael
Choir ( 1967 , Brighten the Corner ) Aretha Franklin ( 1972 , Amazing Grace ) Alan Price used the tune for his song `` Changes '' in the 1973 film O Lucky Man !
, which was reused in a Volkswagen commercial of the same name with Paula Hamilton in the 1980s .
</item 6>

<item 7>
Joy to the World (Three Dog Night song)
Axton wanted to persuade his record producers to record a new melody he had written and the producers asked him to sing any words to the tune . A member of
Three Dog Night said that the original lyrics to the song were `` Jeremiah was a prophet '' but `` no one liked that '' . When Hoyt Axton performed the song to
the group , two of the three main vocalists -- Danny Hutton and Cory Wells -- rejected the song , but Chuck Negron felt that the band needed a `` silly song ''
to help bring the band back together as a working unit . Negron also felt that the song `` was n't even close to our best record , but it might have been one of
our most honest . '' The song was recorded by Three Dog Night at American Recording Company , produced by Richard Podolor , and engineered by Bill Cooper .
Unlike most Three Dog Night songs recorded at that point , instead of having just the three main vocalists singing harmony , the song was recorded with all
seven members of the band singing . Drummer Floyd Sneed sings the deep lyric `` I wan na tell you '' towards the end of the song .
</item 7>

<item 8>
What a Friend We Have in Jesus
Statistically , the majority of Indonesians are Muslim ( around 76 % ) but native religion elements have up to 90 % of the total population and consequently the
hymn is widely known only among musicians , scholars and Indonesia 's Christian community . However , prior to when Suharto seized power in 1967 , the same
music was adopted for a popular patriotic song titled `` Ibu Pertiwi '' . In Hindi , the hymn is a very important song and is sung as `` Yeshu kaisa dost pyara
'' . In Marathi , the hymn has been translated as `` Kon Mitra Yeshuwani '' By Mary Bessel. The song is common during solemn services ( Passion week and burial
) . In Malayalam , the hymn as `` Enthu Nallore sakhi Yesu '' is sung to comfort and as an invitation to Christ . This hymn had been translated into Telugu and
it is sung during occasions as a song of comfort and solace .
</item 8>

<item 9>
What a Friend We Have in Jesus
Glen Campbell ( 1989 , Favorite Hymns ) Driving Miss Daisy ( 1989 ) sung at Little Friendship Baptist Church in Atlanta , Georgia Ike & Tina Turner ( 1974 , The
Gospel According to Ike & Tina ) The John Tesh Project ( 2000 , Pure Hymns ) Amy Grant recorded it as part of the medley `` What a Friend We Have in Jesus / Old
Rugged Cross / How Great Thou Art '' on her 2002 studio album Legacy ... Hymns and Faith , and later included on her 2015 compilation album Be Still and Know
... Hymns & Faith . Alan Jackson ( 2006 , Precious Memories ) Brad Paisley ( 2008 , Play ) Ronnie Milsap ( 2009 , Then Sings My Soul ) Monty Alexander ( 2013 ,
Uplift 2 ) In asia ( edit ) In Japan , the hymn 's title was originally translated as `` Itsukushimi Fukaki '' ( いつくしみ 深き , lit . `` Merciful '' ) , which is
what it is best known by .
</item 9>

<item 10>
Graph query row:
work: What a Friend We Have in Jesus
person: Joseph M. Scriven
relationship: CREATED
role: None
</item 10>

<item 11>
What a Friend We Have in Jesus
wikipedia.org/w/index.php?title=What_a_Friend_We_Have_in_Jesus&oldid=831327264 '' Categories : 1928 songs Canadian Christian hymns Columbia Records singles Glen
Campbell songs Mississippi John Hurt songs Pace Jubilee Singers songs Songs about Jesus Washington Phillips songs Hidden categories : Articles with hAudio
microformats Articles containing Japanese - language text Articles with trivia sections from February 2018 All articles with trivia sections Talk Contents About
Wikipedia Wikisource 日本 語 Norsk Svenska 中文 Edit links This page was last edited on 20 March 2018 , at 00 : 54 . Text is available under the Creative Commons
Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a
registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 11>

<item 12>
Horatio Spafford
When peace , like a river , attendeth my way , When sorrows like sea billows roll ; Whatever my lot , Thou hast taught me to say , It is well , it is well with
my soul . ( Refrain :) It is well ( it is well ) , with my soul ( with my soul ) , It is well , it is well with my soul . Though Satan should buffet , though
trials should come , Let this blest assurance control , That Christ hath regarded my helpless estate , And hath shed His own blood for my soul . ( Refrain ) My
sin , oh the bliss of this glorious thought ! My sin , not in part but the whole , Is nailed to His cross , and I bear it no more , Praise the Lord , praise the
Lord , O my soul ! ( Refrain ) For me , be it Christ , be it Christ hence to live : If Jordan above me shall roll , No pain shall be mine , for in death as in
life Thou wilt whisper Thy peace to my soul .
</item 12>

<item 13>
Joy to the World (Three Dog Night song)
Sugar '' -- The Archies 1970 : `` Bridge over Troubled Water '' -- Simon & Garfunkel 1971 : `` Joy to the World '' -- Three Dog Night 1972 : `` The First Time
Ever I Saw Your Face '' -- Roberta Flack 1973 : `` Tie a Yellow Ribbon Round the Ole Oak Tree '' -- Tony Orlando and Dawn 1974 : `` The Way We Were '' -- Barbra
Streisand 1975 : `` Love Will Keep Us Together '' -- Captain & Tennille 1976 : `` Silly Love Songs '' -- Wings 1977 : `` Tonight 's the Night ( Gonna Be Alright
) '' -- Rod Stewart 1978 : `` Shadow Dancing '' -- Andy Gibb 1979 : `` My Sharona '' -- The Knack Complete list ( 1946 -- 1959 ) ( 1960 -- 1979 ) ( 1980 -- 1999
) ( 2000 -- 2019 ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 13>

<item 14>
What a Friend We Have in Jesus
Jump up ^ George Washington Phillips : Jesus Is My Friend at AllMusic . Retrieved August 24 , 2015 . Jump up ^ `` Volkswagen Golf -- Paula Hamilton -- 1987 --
UK Advert '' . Retro Commercials . March 13 , 2010 . Retrieved September 26 , 2011 . Jump up ^ `` Pure Hymns overview '' . Allmusic . Retrieved July 4 , 2010 .
Jump up ^ `` Monty Alexander UPLIFT 2 '' . Jazz Legacy Productions . Retrieved January 11 , 2014 . Jump up ^ `` Itsukushimi Fukaki song sheet '' ( PDF ) .
Retrieved 2007 - 07 - 16 . ^ Jump up to : `` 312 : What a Friend We Have in Jesus '' . Retrieved 2008 - 03 - 19 . Jump up ^ Christhiya Keerthanangal ( Christian
Hymns ) . 2007 . Hymn 173 . External links ( edit ) Piano score ( pdf ) at Timeless Truths Text , MIDI ,
</item 14>

<item 15>
Sgt. Pepper's Lonely Hearts Club Band
McCartney acts as the master of ceremonies near the end of the `` Sgt . Pepper 's Lonely Hearts Club Band '' track , introducing Starr as an alter ego named
Billy Shears . The song then segues into `` With a Little Help from My Friends '' amidst a moment of crowd cheer that Martin had recorded during a Beatles
concert at the Hollywood Bowl . Womack describes Starr 's baritone lead vocals as `` charmingly sincere '' and he credits them with imparting an element of ``
earnestness in sharp contrast with the ironic distance of the title track '' . Lennon and McCartney 's call and response backing vocals ask Starr questions
about the meaning of friendship and true love . In MacDonald 's opinion , the lyric is `` at once communal and personal ... touchingly rendered by Starr ( and )
meant as a gesture of inclusivity ; everyone could join in . '' Womack agrees , identifying `` necessity of community '' as the song 's `` central ethical tenet
'' , a theme that he ascribes to the album as a whole .
</item 15>

<item 16>
What a Friend We Have in Jesus
and piano score for `` What a Friend We Have in Jesus '' at HymnSite.com `` What a Friend We Have in Jesus '' Mp3 and lyrics ( hide ) Washington Phillips
Original Columbia 78 rpm records ( chronological ) `` Lift Him Up That 's All '' / `` Take Your Burden to the Lord and Leave It There '' `` Denomination Blues
-- Part 1 '' / `` Denomination Blues -- Part 2 '' `` Mother 's Last Word to Her Son '' / `` Paul and Silas in Jail '' `` What Are They Doing in Heaven Today ''
/ `` Jesus Is My Friend '' `` I Am Born to Preach the Gospel '' / `` Train Your Child '' `` A Mother 's Last Word to Her Daughter '' / `` I 've Got the Key to
the Kingdom '' `` I Had a Good Father and Mother '' / `` The Church Needs Good Deacons '' Later song releases `` You Ca n't Stop a Tattler -- Part 1 '' `` You
Ca n't Stop a Tattler -- Part 2 '' Related articles List of songs ( with recording & catalogue details ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 16>

<item 17>
Go Tell It on the Mountain (song)
3 AM 1965 : Ray Conniff Singers on the album Here We Come A-Caroling 1971 : Bob Marley and the Wailers featuring Peter Tosh on the album The Best of The Wailers
1981 : Anne Murray on the album Christmas Wishes 1990 : Dolly Parton on the album Home for Christmas 1993 : Bruce Cockburn on the album Christmas 1996 : Vanessa
L. Williams on the album Star Bright 1998 : Cece Winans on the album His Gift 1999 : Garth Brooks on the album Garth Brooks and the Magic of Christmas 1999 :
Jewel on the album Joy : A Holiday Collection 2001 : Candi Staton on the album Christmas in My Heart 2001 : Fred Hammond on the album Christmas ... Just
Remember 2001 : Sara Evans on the album Country Christmas 2001 2002 : Jim Nabors on the album Jim Nabors Christmas 2003 : Oh Susanna on the album Maybe This
Christmas Too ?
</item 17>

<item 18>
What a Friend We Have in Jesus
What a Friend We Have in Jesus - wikipedia What a Friend We Have in Jesus Jump to : navigation , search `` What a Friend We Have in Jesus '' Song Genre Hymn
Composer ( s ) Charles C. Converse ( 1868 ) Lyricist ( s ) Joseph M. Scriven ( 1855 ) `` What a Friend We Have in Jesus '' is a Christian hymn originally
written by Joseph M. Scriven as a poem in 1855 to comfort his mother who was living in Ireland while he was in Canada . Scriven originally published the poem
anonymously , and only received full credit for it in the 1880s . The tune to the hymn was composed by Charles Crozat Converse in 1868 . William Bolcom composed
a setting of the hymn . The hymn also has many versions with different lyrics in multiple languages . The Handbook to the Lutheran Hymnal notes , `` In spite of
the fact that this hymn , with its tune , has been criticized as being too much on the order of the sentimental gospel type , its popularity remains strong ,
and the hymn retains a place in modern hymnals . ''
</item 18>

<item 19>
Go Tell It on the Mountain (song)
Marsh does not document this claim , but notes that Hamer was highly active in civil rights work beginning in the 1950s , and that the use of the Exodus story
and the singing of spirituals played a central role in her activities . Little Big Town 's 2006 non-album single version reached No. 35 on the Hot Country Songs
chart . Other artists who have recorded the song ( chiefly on either Christmas - themed music albums or collections of spirituals or folk songs ) include : 195
? : Mahalia Jackson on the album Silent Night , Holy Night 1960 : Bobby Darin on the album The 25th Day of December 1964 : Gordon MacRae on the album Firestone
Presents Your Christmas Favorites , Volume 3 1964 : Bing Crosby and Frank Sinatra on the album 12 Songs of Christmas 1964 : Simon & Garfunkel on the album
Wednesday Morning ,
</item 19>

<item 20>
What a Friend We Have in Jesus
It is translated as `` Preethi gala mana Yesu '' and it is listed in the Andhra Kraisthava Keerthanalu ( Andhra Christian hymnals ) as hymn No. 407 . In India ,
the hymn sung in Konkani , `` Dulob Jezu '' , was translated by Felix Paul Noronha of Mangalore . In popular culture ( edit ) This section indiscriminately
collects miscellaneous information . Please compress this material to remove any irrelevant or unimportant information . ( February 2018 ) A version was sung
during World War I with the line `` When this bloody war is over '' in place of the original title . The tune was used in the 1969 film , Oh ! What a Lovely War
with the title `` When This Lousy War Is Over '' . The tune was used in Alan Price 's song Changes , which was written for the 1973 film O Lucky Man ! and later
became a hit when used in the 1987 Volkswagen Golf television commercial . The tune was in the labor protest movement due to its wide popularity .
</item 20>
=== END ITEM id=ef047e789b8bb711 ===

=== ITEM id=e09e7b613c3b13a2 ===
Gold sentences and facts:
Sentence 0: The first mention of the expression `` Apostles ' Creed '' occurs in a letter of AD 390 from a synod in Milan and may have been associated with the belief , widely accepted in the 4th century , that , under the inspiration of the Holy Spirit , each of the Twelve Apostles contributed an article of a creed .
  Fact 0.0: The first mention of the expression Apostles' Creed occurs in a letter of AD 390.
  Fact 0.1: The letter was from a synod in Milan.
  Fact 0.2: The expression Apostles' Creed may have been associated with a belief.
  Fact 0.3: The belief was widely accepted in the 4th century.
  Fact 0.4: The belief was that, under the inspiration of the Holy Spirit, each of the Twelve Apostles contributed an article of a creed.
Sentence 1: The title Symbolum Apostolicum ( Symbol or Creed of the Apostles ) appears for the first time in a letter , probably written by Ambrose , from a Council in Milan to Pope Siricius in about AD 390 `` Let them give credit to the Creed of the Apostles , which the Roman Church has always kept and preserved undefiled '' . But what existed at that time was not what is now known as the Apostles ' Creed but a shorter statement of belief that , for instance , did not include the phrase `` maker of heaven and earth '' , a phrase that may have been inserted only in the 7th century .
  Fact 1.0: The title Symbolum Apostolicum (Symbol or Creed of the Apostles) appears for the first time in a letter.
  Fact 1.1: The letter was probably written by Ambrose.
  Fact 1.2: The letter was from a Council in Milan to Pope Siricius.
  Fact 1.3: The letter dates to about AD 390.
  Fact 1.4: The letter says: Let them give credit to the Creed of the Apostles, which the Roman Church has always kept and preserved undefiled.
  Fact 1.5: What existed at that time was not what is now known as the Apostles' Creed.
  Fact 1.6: What existed at that time was a shorter statement of belief.
  Fact 1.7: That shorter statement did not include the phrase maker of heaven and earth, for instance.
  Fact 1.8: The phrase maker of heaven and earth may have been inserted only in the 7th century.

Retrieved items:
<item 1>
Apostles' Creed
7 . Jump up ^ Creeds of Christendom , with a History and Critical notes , II . The History of Creeds , Christian Classics Ethereal Library , July 13 , 2005 ,
retrieved May 19 , 2011 Jump up ^ Kelly , JND ( 1972 ) , Early Christian Creeds ( third ed . ) , London : Longman , Green & Co , pp. 398 -- 434 . Jump up ^
Bettenson , Henry ; Maunder , Chris ( 1999 ) , Documents of the Christian Church ( 3 ed . ) , New York : Oxford University Press , p. 26 . Jump up ^ `` Origin
of the Creed '' , Catholic Encyclopedia , New advent . Jump up ^ Trillhaas , Wolfgang , `` Creeds , Lutheran Attitude Toward '' , in Bodensieck , Julius , The
Encyclopedia of the Lutheran Church , A -- E , Minneapolis : Augsburg , p. 629 .
</item 1>

<item 2>
Apostles' Creed
For infants , it is the professing of the faith by the parents , sponsors , and congregation on behalf of the candidate ( s ) ; for confirmands , it is the
professing of the faith before and among the congregation . For the congregation , it is a reaffirmation of their professed faith . Do you believe in God ? I
believe in God , the Father Almighty , creator of heaven and earth . Do you believe in Jesus Christ ? I believe in Jesus Christ , his only Son , our Lord , who
was conceived by the Holy Spirit , born of the Virgin Mary , suffered under Pontius Pilate , was crucified , died , and was buried ; he descended to the dead .
On the third day he rose again ; he ascended into heaven , is seated at the right hand of the Father , and will come again to judge the living and the dead . Do
you believe in the Holy Spirit ? I believe in the Holy Spirit , the holy catholic church , the communion of saints , the forgiveness of sins , the resurrection
of the body , and the life everlasting .
</item 2>

<item 3>
Apostles' Creed
Archived from the original on June 5 , 2011 . Retrieved May 19 , 2011 . ^ Jump up to : `` Apostles ' Creed '' , Dictionary of the Christian Church , Oxford
University Press , 2005 , p. 90 , ISBN 978 - 0 - 19 - 280290 - 3 . Jump up ^ Day , Gardiner Mumford ( 1963 ) , The Apostles ' Creed : an interpretation for
today , Scribner , p. 33 . Jump up ^ McGiffert , Arthur Cushman ( 2008 ) , The Apostles ' Creed : Its Origin , Its Purpose , and Its Historical Interpretation ,
p. 42 , ISBN 0 - 559 - 85199 - 5 . Jump up ^ Bettenson , Henry , ed. ( 1963 ) , Documents of the Christian Church ( 2nd ed . ) , London , p. 23 . Jump up ^
Lynch , Joseph ( 1992 ) , The Medieval Church , London and NY : Longman , p. 7 .
</item 3>

<item 4>
Apostles' Creed
Ἀμήν . English translations ( edit ) Ecumenical version ( edit ) 15th - century Flemish tapestry illustrating the first four articles of the Creed The English
Language Liturgical Consultation ( ELLC ) is an international ecumenical group whose primary purpose is to provide ecumenically accepted texts for those who use
English in their liturgy . In 1988 it produced a translation of the Apostles ' Creed , distinguished among other things by its avoidance of the word `` his ''
in relation to God . The text is as follows : I believe in God , the Father almighty , creator of heaven and earth . I believe in Jesus Christ , God 's only Son
, our Lord , who was conceived by the Holy Spirit , born of the Virgin Mary , suffered under Pontius Pilate , was crucified , died , and was buried ; he
descended to the dead . On the third day he rose again ; he ascended into heaven , he is seated at the right hand of the Father , and he will come to judge the
living and the dead .
</item 4>

<item 5>
Apostles' Creed
But what existed at that time was not what is now known as the Apostles ' Creed but a shorter statement of belief that , for instance , did not include the
phrase `` maker of heaven and earth '' , a phrase that may have been inserted only in the 7th century . This illumination from a 13th - century manuscript shows
the apostles writing the Creed , receiving inspiration from the Holy Spirit . The account of the origin of this creed , the forerunner and principal source of
the Apostles ' Creed , as having been jointly created by the Apostles under the inspiration of the Holy Spirit , with each of the twelve contributing one of the
articles , was already current at that time . The earlier text evolved from simpler texts based on Matthew 28 : 19 , part of the Great Commission , and it has
been argued that it was already in written form by the late 2nd century ( c. 180 ) .
</item 5>

<item 6>
Apostles' Creed
Under Pontius Pilate , He was crucified , died , and was buried . suffered under Pontius Pilate , was crucified , died and was buried ; 5 . He descended to the
dead . On the third day he rose again . he descended into hell ; on the third day he rose again from the dead ; 6 . He ascended into heaven and is seated at the
right hand of the Father . he ascended into heaven , and is seated at the right hand of God the Father almighty ; 7 . He will come again to judge the living and
the dead . from there he will come to judge the living and the dead . 8 . I believe in the Holy Spirit , I believe in the Holy Spirit , 9 . the holy catholic
Church , the communion of saints , the holy catholic Church , the communion of saints , 10 . the forgiveness of sins , the forgiveness of sins , 11 . the
resurrection of the body , the resurrection of the body , 12 . and the life everlasting . Amen . and life everlasting . Amen .
</item 6>

<item 7>
Apostles' Creed
180 ) . While the individual statements of belief that are included in the Apostles ' Creed -- even those not found in the Old Roman Symbol -- are found in
various writings by Irenaeus , Tertullian , Novatian , Marcellus , Rufinus , Ambrose , Augustine , Nicetas , and Eusebius Gallus , the earliest appearance of
what we know as the Apostles ' Creed was in the De singulis libris canonicis scarapsus ( `` Excerpt from Individual Canonical Books '' ) of St. Pirminius (
Migne , Patrologia Latina 89 , 1029 ff . ) , written between 710 and 714 . Bettenson and Maunder state that it is first from Dicta Abbatis Pirminii de singulis
libris canonicis scarapsus ( idem quod excarpsus , excerpt ) , c. 750 . This longer Creed seems to have arisen in what is now France and Spain . Charlemagne
imposed it throughout his dominions , and it was finally accepted in Rome , where the Old Roman Symbol or similar formulas had survived for centuries .
</item 7>

<item 8>
Apostles' Creed
And all respond : Amen . Profession of faith at Mass ( edit ) Since the 2002 edition , the Apostles ' Creed is included in the Roman Missal with the indication
, `` Instead of the Niceno - Constantinopolitan Creed , especially during Lent and Easter time , the baptismal Symbol of the Roman Church , known as the
Apostles ' Creed , may be used . '' Previously the Nicene Creed was the only profession of faith that the Missal gave for use at Mass , except in Masses for
children ; but in some countries use of the Apostles ' Creed was already permitted . Use in the divine office ( edit ) In the 1962 Breviary , authorized by
Summorum Pontificum , the Apostles ' Creed is recited at Prime and Compline on certain days during Advent and Lent as part of the Preces , a series of versicles
and responses preceded by Kyrie , eleison ( `` Lord , have mercy '' ) and the Our Father . In prior editions , it was also said after the Our Father and Hail
Mary before Matins and Prime , and after Compline .
</item 8>

<item 9>
Apostles' Creed
The United Methodist Hymnal also contains ( at # 882 ) what it terms the `` Ecumenical Version '' of this creed which is the ecumenically accepted modern
translation of the International Committee on English Texts ( 1975 ) as amended by the subsequent successor body , the English Language Liturgical Consultation
( 1987 ) . This form of the Apostles ' Creed can be found incorporated into the Eucharistic and Baptismal Liturgies in the Hymnal and in The United Methodist
Book of Worship , and hence it is growing in popularity and use . The word `` catholic '' is intentionally left lowercase in the sense that the word catholic
applies to the universal and ecumenical Christian church . I believe in God the Father Almighty , maker of heaven and earth ; And in Jesus Christ his only Son
our Lord : who was conceived by the Holy Spirit , born of the Virgin Mary , suffered under Pontius Pilate , was crucified , dead , and buried ; the third day he
rose from the dead ; he ascended into heaven , and sitteth at the right hand of God the Father Almighty ; from thence he shall come to judge the quick and the
dead .
</item 9>

<item 10>
Apostles' Creed
Catholic Church ( edit ) Rite of Baptism ( edit ) An interrogative form of the Apostles ' Creed is used in the Rite of Baptism ( for both children and adults )
. The minister of baptism asks the following questions ( ICEL , 1974 ) : Do you believe in God , the Father almighty , creator of heaven and earth ? Do you
believe in Jesus Christ , his only Son , our Lord , who was born of the Virgin Mary , was crucified , died , and was buried , rose from the dead , and is now
seated at the right hand of the Father ? Do you believe in the Holy Spirit , the holy catholic Church , the communion of saints , the forgiveness of sins , the
resurrection of the body , and life everlasting ? To each question , the catechumen , or , in the case of an infant , the parents and sponsor ( s ) ( godparent
( s ) ) in his or her place , answers `` I do . '' Then the celebrant says : This is our faith . This is the faith of the Church . We are proud to profess it ,
in Christ Jesus our Lord . And all respond : Amen .
</item 10>

<item 11>
Apostles' Creed
Gospel of James Syriac Infancy Gospel Infancy Gospel of Thomas Epistles of Jesus Christ and Abgarus King of Edessa Gospel of Nicodemus Apostles ' Creed Epistle
to the Laodiceans Epistle to Seneca the Younger Acts of Paul and Thecla First Epistle of Clement Second Epistle of Clement Epistle of Barnabas Epistle of
Ignatius to the Ephesians Epistle of Ignatius to the Magnesians Epistle of Ignatius to the Trallians Epistle of Ignatius to the Romans Epistle of Ignatius to
the Philadelphians Epistle of Ignatius to the Smyrneans Epistle of Ignatius to Polycarp The Shepherd of Hermas Letter of Herod To Pilate the Governor Letter of
Pilate to Herod Gospel of Peter Epistle of Polycarp to the Philippians The Forgotten Books of Eden Conflict of Adam and Eve with Satan Second Book of Enoch
Psalms of Solomon Odes of Solomon Letter of Aristeas 4 Maccabees Story of Ahikar Testaments of the Twelve Patriarchs VIAF : 184281517 GND : 4002465 - 9
</item 11>

<item 12>
Apostles' Creed
Its basis appears to be the old Roman Creed known also as the Old Roman Symbol . Because of the early origin of its original form , it does not address some
Christological issues defined in the Nicene and other Christian Creeds . It thus says nothing explicitly about the divinity of either Jesus or the Holy Spirit .
This makes it acceptable to many Arians and Unitarians . Nor does it address many other theological questions which became objects of dispute centuries later .
The first mention of the expression `` Apostles ' Creed '' occurs in a letter of AD 390 from a synod in Milan and may have been associated with the belief ,
widely accepted in the 4th century , that , under the inspiration of the Holy Spirit , each of the Twelve Apostles contributed an article of a creed . Contents
( hide ) 1 Origin 2 Musical settings 3 Text in Latin 4 Text in Greek 5 English translations 5.1 Ecumenical version 5.2 Roman Catholic Church 5.2. 1 Articles 1
-- 12 5.2. 2 Articles 9 -- 10 5.3 Church of England 5.4 Lutheran Church 5.4.
</item 12>

<item 13>
Apostles' Creed
Anglican communion ( edit ) The Apostles ' Creed is used in the non-Eucharistic services of Matins and Evening Prayer ( Evensong ) . It is invoked after the
recitation or singing of the Canticles , and it is the only part of the services in which the congregation traditionally turns to face the altar , if they are
seated transversely in the quire . Episcopal Church ( United States ) ( edit ) The Episcopal Church uses the Apostles ' Creed as a Baptismal Covenant for those
who are to receive the Rite of Baptism . Regardless of age , candidates are to be sponsored by parents and / or godparents . Youths able to understand the
significance of the Rite may go through the ritual speaking for themselves . Younger children and infants rely on their sponsors to act upon their behalf . 1 .
The celebrant calls for the candidates for Baptism to be presented . 2 . The catechumen or sponsors state their request for Baptism . 3a .
</item 13>

<item 14>
Apostles' Creed
200 . Jump up ^ Roman Missal Apostles ' Creed , Wentworthville : Our Lady of Mount Carmel , 2011 , retrieved September 30 , 2016 . Jump up ^ `` Rite of Baptism
'' , Lutheran Service Book . Jump up ^ `` Baptismal Covenant I '' , The United Methodist Hymnal , p. 35 . Further reading ( edit ) Cannata , Raymond F. ;
Reitano , Joshua D. ( 2013 ) , Rooted : The Apostles ' Creed , Oro Valley , AZ : Doulos Resources , ISBN 978 - 1 - 937063 - 92 - 4 Lochman , Jan Milič ( 1999 )
, `` Apostles ' Creed '' , in Fahlbusch , Erwin , Encyclopedia of Christianity , 1 , Grand Rapids : Wm . B. Eerdmans , pp. 109 -- 10 , ISBN 0 - 8028 - 2413 - 7
External links ( edit ) Wikimedia Commons has media related to Apostles ' Creed .
</item 14>

<item 15>
Apostles' Creed
1 Evangelical Lutheran Worship 5.4. 2 Lutheran Service Book 5.4. 3 Church of Denmark 5.5 United Methodist Church 6 Liturgical use in Western Christianity 6.1
Catholic Church 6.1. 1 Rite of Baptism 6.1. 2 Profession of faith at Mass 6.1. 3 Use in the Divine Office 6.2 Anglican Communion 6.2. 1 Episcopal Church (
United States ) 6.3 Lutheran Church 6.4 Methodism 7 See also 8 Notes 9 References 10 Further reading 11 External links 11.1 English translations Origin ( edit )
The title Symbolum Apostolicum ( Symbol or Creed of the Apostles ) appears for the first time in a letter , probably written by Ambrose , from a Council in
Milan to Pope Siricius in about AD 390 `` Let them give credit to the Creed of the Apostles , which the Roman Church has always kept and preserved undefiled ''
.
</item 15>

<item 16>
Apostles' Creed
See also ( edit ) Christianity portal Nicene Creed Chalcedonian Creed Lutheran Book of Worship Virgin birth of Jesus Passion of Jesus One , Holy , Catholic ,
and Apostolic Church Notes ( edit ) Jump up ^ Not in the sense that the word `` symbol '' has in modern English , but in the original meaning of the word ,
derived from `` Latin symbolum , sign , token , from Greek σύμβολον , token for identification ( by comparing with its counterpart ) , from συμβάλλειν , to
throw together , compare '' . Jump up ^ In a suggested revision of 1923 , this line has `` of the Holy Ghost '' . The Scottish Book of Common Prayer ( 1637 )
has `` which was conceived of the holy Ghost '' . This goes back to the 1559 Book of Common Prayer , which has `` whiche was conceived of the holy Ghost '' .
Jump up ^ This ecumenical version of the English Language Liturgical Consultation ( ELLC ) and its predecessor .
</item 16>

<item 17>
Apostles' Creed
and the life everlasting . Amen . and life everlasting . Amen . Articles 1 -- 12 ( edit ) Pelbartus Ladislaus of Temesvár assigned one special phrase to each
apostle : Peter ( No 1 ) , John ( No 2 ) , James , son of Zebedee ( No 3 ) , Andrew ( No 4 ) , Philip ( No 5a : descendit ad infernos ... ) , Thomas ( No 5b :
ascendit ad caelos ... ) , Bartholomew ( No 6 ) , Matthew ( No 7 ) , James , son of Alphaeus ( No 8 ) , Simon ( No 9 ) , Jude ( No 10 ) , Matthias ( No 11 -- 12
) . Articles 9 -- 10 ( edit ) Anabaptist theologians fought for believer 's baptism under reference to a biblical understanding of the creed : Leonhart : Which
of the articles of the creed deal with baptism ?
</item 17>

<item 18>
Apostles' Creed
It has been argued nonetheless that it dates from the second half of the 5th century , though no earlier . Some have suggested that the Apostles ' Creed was
spliced together with phrases from the New Testament . For instance , the phrase `` descendit ad inferos '' ( `` he descended into hell '' ) echoes Ephesians 4
: 9 , `` κατέβη εἰς τὰ κατώτερα μέρη τῆς γῆς '' ( `` he descended into the lower , earthly regions '' ) . It is of interest that this phrase first appeared in
one of the two versions of Rufinus in AD 390 and then did not appear again in any version of the creed until AD 650 . This phrase and that on the communion of
saints are articles found in the Apostles ' Creed , but not in the Old Roman Symbol nor in the Nicene Creed . Musical settings ( edit ) Musical settings of the
Symbolum Apostolorum as a motet are rare .
</item 18>

<item 19>
Apostles' Creed
Keith Getty and Kristyn Getty released an expression of the Apostles ' Creed under the title `` We Believe ( Apostle 's Creed ) '' on their 2016 album Facing a
Task Unfinished . Text in Latin ( edit ) Credo Ecclesiastical Latin pronunciation of the Creed Problems playing this file ? See media help . Credo in Deum
Patrem omnipotentem , Creatorem caeli et terrae , et in Iesum Christum , Filium Eius unicum , Dominum nostrum , qui conceptus est de Spiritu Sancto , natus ex
Maria Virgine , passus sub Pontio Pilato , crucifixus , mortuus , et sepultus , descendit ad infernos , tertia die resurrexit a mortuis , ascendit ad caelos ,
sedet ad dexteram Dei Patris omnipotentis , inde venturus est iudicare vivos et mortuos . Credo in Spiritum Sanctum , sanctam Ecclesiam catholicam , sanctorum
communionem , remissionem peccatorum , carnis resurrectionem , vitam aeternam . Amen .
</item 19>

<item 20>
Apostles' Creed
Apostles ' Creed - wikipedia Apostles ' Creed Jump to : navigation , search The rubric above this 13th - century illuminated manuscript translates `` twelve
articles of faith set out by twelve apostles '' . The Apostles ' Creed ( Latin : Symbolum Apostolorum or Symbolum Apostolicum ) , sometimes entitled Symbol of
the Apostles , is an early statement of Christian belief -- a creed or `` symbol '' . It is widely used by a number of Christian denominations for both
liturgical and catechetical purposes , most visibly by liturgical Churches of Western tradition , including the Catholic Church , Lutheranism and Anglicanism .
It is also used by Presbyterians , Methodists and Congregationalists . The Apostles ' Creed is Trinitarian in structure with sections affirming belief in God
the Father , Jesus Christ His Son and the Holy Spirit . The Apostles ' Creed was based on Christian theological understanding of the Canonical gospels , the
letters of the New Testament and to a lesser extent the Old Testament . Its basis appears to be the old Roman Creed known also as the Old Roman Symbol .
</item 20>
=== END ITEM id=e09e7b613c3b13a2 ===
