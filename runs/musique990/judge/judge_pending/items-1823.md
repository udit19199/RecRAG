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

This file has 2 items.

=== ITEM id=6aad68834d936c8d ===
Gold sentences and facts:
Sentence 0: He joined Barnsley in 1988 and played 80 league games for them, scoring 30 goals. Currie joined Nottingham Forest in January 1990, and made his debut for them on 3 February, although in August 1990 he moved again to join Oldham.
  Fact 0.0: Currie joined Barnsley in 1988 and played 80 league games for them, scoring 30 goals.
  Fact 0.1: Currie joined Nottingham Forest in January 1990.
  Fact 0.2: Currie made his debut for Nottingham Forest on 3 February.
  Fact 0.3: In August 1990 Currie moved again to join Oldham.
Sentence 1: Mido started his career with Zamalek in Egypt in 1999. He left the club for Gent of Belgium in 2000, where he won the Belgian Ebony Shoe. This led to a move to Dutch side Ajax in 2001, from where he joined Celta Vigo on loan in 2003. His next destination was Marseille in France and he left them for Italian side Roma in 2004. He joined English side Tottenham Hotspur on an 18 - month loan in 2005 and eventually joined the club permanently in 2006. He left the club in 2007 to join Middlesbrough, from whom he joined Wigan Athletic, Zamalek, West Ham United and Ajax on loan. In 2011, he rejoined Zamalek, before joining Barnsley in 2012. He also played for Egypt 51 times, scoring 20 goals. Mido retired from football in June 2013.
  Fact 1.0: Mido started his career with Zamalek in Egypt in 1999.
  Fact 1.1: Mido left Zamalek for Gent of Belgium in 2000.
  Fact 1.2: Mido won the Belgian Ebony Shoe at Gent.
  Fact 1.3: Mido moved to Dutch side Ajax in 2001.
  Fact 1.4: Mido joined Celta Vigo on loan from Ajax in 2003.
  Fact 1.5: Mido's next destination was Marseille in France.
  Fact 1.6: Mido left Marseille for Italian side Roma in 2004.
  Fact 1.7: Mido joined English side Tottenham Hotspur on an 18-month loan in 2005.
  Fact 1.8: Mido joined Tottenham Hotspur permanently in 2006.
  Fact 1.9: Mido left Tottenham Hotspur in 2007 to join Middlesbrough.
  Fact 1.10: Mido later joined Wigan Athletic, Zamalek, West Ham United and Ajax on loan.
  Fact 1.11: In 2011 Mido rejoined Zamalek.
  Fact 1.12: Mido joined Barnsley in 2012.
  Fact 1.13: Mido played for Egypt 51 times, scoring 20 goals.
  Fact 1.14: Mido retired from football in June 2013.

Retrieved items:
<item 1>
Ahmed Salah Hosny
Ahmed Salah Mohammed Hosny Hassan (born 11 July 1979) is a footballer from Egypt who played for VfB Stuttgart and the Egypt national football team. Recently,
Hosny turned to art since he has worked with Amr Diab and Mohamed Hamaki in composing songs in their music albums, and most recently he has played a role (Fu'ad
Hareedy) in the Egyptian series "Sharbat Looz" which has been premiered in the holy month of Ramadan (July 2012).
</item 1>

<item 2>
Manchester United F.C.
Despite major signings, including Joe Jordan, Gordon McQueen, Gary Bailey, and Ray Wilkins, the team failed to achieve any significant results; they finished in
the top two in 1979–80 and lost to Arsenal in the 1979 FA Cup Final. Sexton was dismissed in 1981, even though the team won the last seven games under his
direction. He was replaced by Ron Atkinson, who immediately broke the British record transfer fee to sign Bryan Robson from West Bromwich Albion. Under
Atkinson, Manchester United won the FA Cup twice in three years – in 1983 and 1985. In 1985–86, after 13 wins and two draws in its first 15 matches, the club
was favourite to win the league, but finished in fourth place. The following season, with the club in danger of relegation by November, Atkinson was dismissed.
</item 2>

<item 3>
Thomas D'Alesandro Stadium
Thomas D'Alesandro Stadium, known as Kiryat Haim Stadium, is a multi-purpose stadium in Kiryat Haim, Israel. It is currently used mostly for football matches
and is the home stadium of Hapoel Haifa's youth teams. It used to be home to the first teams of Hapoel as well as Maccabi Haifa, but was replaced by Kiryat
Eliezer Stadium in 1955.
</item 3>

<item 4>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 4>

<item 5>
Currie Cup
The Currie Cup is one of the oldest rugby competitions, with the first games played in 1889 but it was only in 1892 that it became officially known as the
Currie Cup. The competition had its humble beginnings as an inter-province competition in 1884, but when the South African Rugby Board was founded in 1889 it
decided to organize a national competition that would involve representative teams from all the major unions. The original participating unions were Western
Province, Griqualand West, Transvaal and Eastern Province. The first tournament was held in Kimberley and was won by Western Province. For a prize they received
a silver cup donated by the South African Rugby Board, now displayed at the SA Rugby Museum in Cape Town. The story of how the Currie Cup came to be comes from
the first overseas rugby team to tour South Africa in 1891, The British Isles, who carried with them a particularly precious bit of cargo. Among the bags, boots
and balls was a golden cup given to them by Sir Donald Currie, owner of Union - Castle Lines, the shipping company that transported them to the southern tip of
Africa.
</item 5>

<item 6>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 6>

<item 7>
Zavon Hines
Hines was born in Jamaica but has represented England at under-21 level. He began his career with West Ham United as a product of their youth team and has also
played for Burnley, Bradford City and on loan at Coventry City and Bournemouth.
</item 7>

<item 8>
Wes Hart
Wes Hart (born September 14, 1977, in Hollister, California) is an American soccer coach, and the current head coach of the Alabama Crimson Tide women's soccer
team. Hart played six season in Major League Soccer as a defender with the Colorado Rapids and San Jose Earthquakes.
</item 8>

<item 9>
John Terry
Terry made his Chelsea debut on 28 October 1998 as a late substitute in a League Cup tie with Aston Villa; his first start came later that season in an FA Cup
third round match, a 2 -- 0 win over Oldham Athletic. He spent a brief period on loan with Nottingham Forest in 2000 to build up his first team experience and
was the subject of interest from both Forest manager David Platt and Huddersfield Town manager Steve Bruce.
</item 9>

<item 10>
Clarence Behling
Clarence Roy "Dick" Behling (March 16, 1916 in Berlin, Ontario – July 24, 1994) is a former professional hockey player that played for the Detroit Red Wings in
the NHL. He also played for the Kitchener-Waterloo Dutchmen, the Indianapolis Capitals, the Detroit Holzbaugh-Fords, the Harringay Greyhounds and the Baltimore
Orioles.
</item 10>

<item 11>
Arsenal F.C.
For many years Arsenal's away colours were white shirts and either black or white shorts. In the 1969–70 season, Arsenal introduced an away kit of yellow shirts
with blue shorts. This kit was worn in the 1971 FA Cup Final as Arsenal beat Liverpool to secure the double for the first time in their history. Arsenal reached
the FA Cup final again the following year wearing the red and white home strip and were beaten by Leeds United. Arsenal then competed in three consecutive FA
Cup finals between 1978 and 1980 wearing their "lucky" yellow and blue strip, which remained the club's away strip until the release of a green and navy away
kit in 1982–83. The following season, Arsenal returned to the yellow and blue scheme, albeit with a darker shade of blue than before.
</item 11>

<item 12>
David Endt
David Endt (born 6 May 1954) is a Dutch sports journalist, author and columnist. From 1997 to June 2013 he was the team manager of Ajax before Technical
Director Edwin van der Sar expressed that his services would no longer be required within the club.
</item 12>

<item 13>
List of Premier League players
The first player to reach the milestone was midfielder Gary Speed, in representation of Leeds United, Everton, Newcastle United and Bolton Wanderers; his 500th
match was Bolton's 4 -- 0 win over West Ham United on 9 December 2006. Speed held the record for most appearances until 14 February 2009, when goalkeeper David
James played his 536th match, for Portsmouth against his former team Manchester City. James ended with 572 appearances, a record which was broken by Ryan Giggs
on 14 May 2011, having played all of his matches for Manchester United. On 25 September 2017, Gareth Barry broke Giggs' record by playing his 633rd match, West
Bromwich Albion's 2 -- 0 loss at Arsenal.
</item 13>

<item 14>
Adam Burt
Burt played four seasons for the Ontario Hockey League's North Bay Centennials before joining the Whalers organization. He made his NHL debut for Hartford in
the 1988–89 season, and he remained with the franchise through its transformation into the Carolina Hurricanes in 1997. Burt parted ways with the Hurricanes on
March 6, 1999, when he was traded to the Philadelphia Flyers in exchange for Andrei Kovalenko. Burt played his final NHL season with the Atlanta Thrashers in
2000–01.
</item 14>

<item 15>
Paul Rowe (Canadian football)
Born in Victoria, British Columbia, he played for the Calgary Bronks (1938 to 1940) and Calgary Stampeders (1945 to 1950). He was captain of the team when
Calgary won the Grey Cup in 1948 and played in the finals in 1949. In 1948, he was awarded the Dave Dryburgh Memorial Trophy.
</item 15>

<item 16>
Shaker Mahmoud
Shaker Mahmoud Hamza (born 5 May 1960) is an Iraqi football midfielder who played for Iraq in the 1986 FIFA World Cup. He also played for Al-Shabab.
</item 16>

<item 17>
Sinead Farrelly
Sinead Louise Farrelly (born November 16, 1989) is a retired American professional soccer midfielder. She previously played for Boston Breakers of the National
Women's Soccer League. In 2011, she played for the Philadelphia Independence of the WPS and was a member of the United States U-23 women's national soccer team.
She was selected by the Philadelphia Independence as the No. 2 overall pick in the 2011 WPS Draft from University of Virginia. She was a Hermann Trophy
semifinalist in 2009.
</item 17>

<item 18>
De Herdgang
De Herdgang is a football training facility in Eindhoven, Netherlands. It serves as the training ground and youth academy of PSV Eindhoven and also accommodates
its amateur teams. As of the 2014/2015 season Jong PSV play their home games at this facility.
</item 18>

<item 19>
Preki
Louis Storm. He played two seasons in St. Louis before being bought by Everton manager Howard Kendall for GBP 100,000 in the summer of 1992 following a trial.
He made 53 appearances for the Blues, 28 of those as a substitute. In June 1994, Preki signed with the San Jose Grizzlies of the Continental Indoor Soccer
League where he rejoined Bob McNab from his Tacoma days. He played eight games, scoring sixteen goals, before returning to England in August 1994 to play for
Portsmouth. On July 5, 1995, the Grizzlies purchased Preki's contract from Portsmouth. He was the CISL's second leading scorer and league MVP.
</item 19>

<item 20>
Debabrata Das
Debabrata Das is a cricketer who plays domestic cricket for Bengal and the IPL franchise Kolkata Knight Riders (KKR). Das first came to prominence as the member
of the Indian Under-19 team in 2005. One of the older members of the Indian U19 World Cup squad which was defeated by Pakistan in the 2006 ICC Under-19 Cricket
World Cup final, this right-handed batsman only broke into the team during the Afro-Asia U19 Cup in November 2005. He obviously did enough to impress the
selectors as he played in every match and scored 156 runs in his six innings to date. However, he was unable to make the transition to the senior national team
despite good performances for Bengal in the domestic one-day competition.
</item 20>

<item 21>
West Dallas Kings
West Dallas Kings were an American soccer team, founded in 2001 by Michael Gordon, Reagan Angell, and David Angell, who were members of the United Soccer
Leagues Premier Development League (PDL), the fourth tier of the American Soccer Pyramid, for only one season. Coached by Jim Benedek.
</item 21>

<item 22>
Gerry Gazzard
Gerald Gazzard (15 March 1925 – 29 September 2006) was an English footballer who played for West Ham United and Brentford.
</item 22>

<item 23>
Second City derby
815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final
27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
</item 23>

<item 24>
Bae Hae-min
He began his club career in South Korea with K-League side FC Seoul. He made his debut in the Hauzen Cup, a league cup competition operated by the K-League, in
May 2008 however he moved on loan to Czech Republic side FK Viktoria Žižkov later that year. Bae made his regular league debut for FC Seoul in May 2011 in a
home game against Gyeongnam FC when he came on as a substitute. He would go on to make two further substitute appearances in the league as well as a start in
the league cup competition that season before he left the club.
</item 24>

<item 25>
Antar Osmani
An Algerian international from 1989 to 1992, he was a member of the Algeria national football team that won the 1990 African Cup of Nations and the 1991
Afro-Asian Cup of Nations. He was also a member of the Algeria under-20 national team that won the 1979 African Youth Championship.
</item 25>

<item 26>
James Hemming
James Hemming died in Kingston Hospital, Kingston upon Thames, leaving an estate worth £1,615,879 net. Beneficiaries from his will included Oxfam, National
Children's Bureau, Amnesty International UK, Friends of the Earth, World Wide Fund for Nature, Greenpeace, Cancer Research Campaign, British Humanist
Association, Arthritis and Rheumatism Council, Unicef, and the Adlerian Society for Individual Psychology.
</item 26>

<item 27>
Trevor Dark
Trevor Charles Dark (born 29 January 1961) is a former professional footballer who played in the Football League for Birmingham City. He played as a winger.
</item 27>

<item 28>
Tony Mulder
He was born in Rotterdam in 1955, and his family emigrated to Australia in 1957. He studied political science at the University of Tasmania.
</item 28>

<item 29>
Marko Arnautović
Arnautović began his career in his native Austria playing in the youth teams for a number of clubs in the Vienna area before he signed a contract with Dutch
club Twente in 2006. He impressed at De Grolsch Veste and after a fine 2008–09 season he joined Italian giants Inter Milan on loan, where he made only three
appearances due to injury. He joined German side Werder Bremen in June 2010 and became a regular member of the first team. In September 2013, Arnautović joined
English side Stoke City. He spent four seasons in Stoke scoring 26 goals in 145 appearances. He joined West Ham United in July 2017 for a fee of £20 million.
</item 29>

<item 30>
Dundas Shamrocks Junior Rugby League Football Club
The Dundas Shamrocks Junior Rugby League Football Club was formed in the mid-1960s as an attachment to St Patrick's Marist College Dundas' sports auxiliary for
weekend rugby league within the Balmain Junior Rugby League competition. In the mid-1990s the school sports auxiliary ceased to exist and the club was
rechristened the Dundas Shamrocks. The club has been a member of the Balmain Junior Rugby League since its inception in the 1960s and provides teams for age
groups from under 6's to A-Grade.
</item 30>

<item 31>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 31>

<item 32>
List of Premier League managers
Sam Allardyce has managed the most teams in the Premier League, having taken charge of seven different clubs: Bolton Wanderers, Newcastle United, Blackburn
Rovers, West Ham United, Sunderland, Crystal Palace and Everton.
</item 32>

<item 33>
Tom Liner
Tom Liner (born November 27, 1970, in Redwood City, California) is a former U.S. soccer goalkeeper who currently coaches the Foothill College men’s soccer team.
He played two seasons in Major League Soccer with the San Jose Clash as well as in the USISL and lower Austrian divisions.
</item 33>

<item 34>
Hanover
Hannover 96 (nickname Die Roten or 'The Reds') is the top local football team that plays in the Bundesliga top division. Home games are played at the HDI-Arena,
which hosted matches in the 1974 and 2006 World Cups and the Euro 1988. Their reserve team Hannover 96 II plays in the fourth league. Their home games were
played in the traditional Eilenriedestadium till they moved to the HDI Arena due to DFL directives. Arminia Hannover is another very traditional soccer team in
Hanover that has played in the first league for years and plays now in the Niedersachsen-West Liga (Lower Saxony League West). Home matches are played in the
Rudolf-Kalweit-Stadium.
</item 34>

<item 35>
Junior Stanislas
He started his career in the youth team of West Ham United at the age of 10 in 2000. He signed a three-year academy contract in the summer of 2006, playing
regularly for the under-18 side and reserves. In November 2008, he joined League One club Southend United on a six-week loan. He made his first-team debut for
West Ham in March 2009, at the age of 19. He signed a three-and-a-half-year contract in April 2009.
</item 35>

<item 36>
David Currie (footballer)
He joined Barnsley in 1988 and played 80 league games for them, scoring 30 goals. Currie joined Nottingham Forest in January 1990, and made his debut for them
on 3 February, although in August 1990 he moved again to join Oldham.
</item 36>

<item 37>
1872 FA Cup Final
The 1872 FA Cup Final was a football match between Wanderers and Royal Engineers on 16 March 1872 at Kennington Oval in London. It was the final of the first
staging of the Football Association Challenge Cup (known in the modern era as the FA Cup), which became the primary cup competition in English football and the
oldest football competition in the world. Fifteen teams entered the competition in its first season and, due to the rules in place at the time, Wanderers
reached the final having won only one match in the four preceding rounds. In the semi-finals, they drew with the Scottish club Queen's Park, but reached the
final when the Scots withdrew from the competition as they could not afford to return to London for a replay.
</item 37>

<item 38>
Newcastle United F.C.
The club found it difficult to adjust to the Second Division and were nearly further relegated in the 1937 -- 38 season, when they were spared on goal averages.
However, when World War II broke in 1939, Newcastle had a chance to regroup, and in the War period, they brought in Jackie Milburn, Tommy Walker and Bobby
Cowell. They were finally promoted back to the First Division at the end of the 1947 -- 48 season. During the 1950s, Newcastle won the FA Cup trophy on three
occasions within a five - year period, beating Blackpool in 1951, Arsenal in 1952, and Manchester City in 1955. However, after this last FA Cup victory the club
fell back into decline and were relegated to the Second Division once again at the end of the 1960 -- 61 season under the management of Charlie Mitten. Mitten
left after one season in the Second Division and was replaced by former player Joe Harvey. Newcastle returned to the First Division at the end of the 1964 -- 65
season after winning the Second Division title.
</item 38>

<item 39>
José Quirante
He played for FC Barcelona and Real Madrid. When playing for Real, he did not give up his attachment to Barcelona. He was the first footballer to play for the
two rivals.
</item 39>

<item 40>
Sam Fletcher (soccer)
Sam Fletcher (1890 in Manchester, England – 22 January 1972 in Cranston, Rhode Island) was an English football (soccer) full back who played professionally in
England, Canada and the United States. He later coached the Brown University soccer team.
</item 40>

<item 41>
Phillip Buffington
Phillip Buffington (born December 27, 1986) is an American soccer player who has played for Mississippi Brilla, Dandaloo Lions FC, and Harrisburg City Islanders
professionally. He currently coaching at Jackson Academy in Mississippi. He is the older brother of infamous Liverpool fan, Will Buffington.
</item 41>

<item 42>
Frank Lampard
Frank Lampard OBE Lampard with Chelsea in 2008 Full name Frank James Lampard Date of birth (1978 - 06 - 20) 20 June 1978 (age 40) Place of birth Romford,
England Height 6 ft 0 in (1.84 m) Playing position Midfielder Club information Current team Derby County (manager) Youth career 1994 -- 1995 West Ham United
Senior career * Years Team Apps (Gls) 1995 -- 2001 West Ham United 148 (24) 1995 -- 1996 → Swansea City (loan) 9 (1) 2001 -- 2014 Chelsea 429 (147) 2014 -- 2015
Manchester City 32 (6) 2015 -- 2016 New York City 29 (15) Total 647 (193) National team 1997 -- 2000 England U21 19 (9) 1998 England B (0) 1999 -- 2014 England
106 (29) Teams managed 2018 -- Derby County * Senior club appearances and goals counted for the domestic league only
</item 42>

<item 43>
Colin O'Mahony
Colin O'Mahony is a Gaelic footballer from County Kerry. He has been a key player in much underage success for the county. He was part of the Kerry minor panel
that won the 2004 Munster Championship and later lost out to Tyrone in the All Ireland final. He then moved on to the Under 21 side where again he won a Munster
Championship and later helped Kerry to a first Under 21 All Ireland title in 10 years when they beat Kildare in the final. After some impressive displays with
the Under 21s he got a call up to the county junior team where he won his second Munster Championship of the year, he was back with the junior team once in 2010
when he won another Munster title and helped Kerry to a place in the All Ireland final where they were shocked by Sligo on the day.
</item 43>

<item 44>
Wilfried Gröbner
Wilfried Gröbner (born 18 December 1949) is a German former footballer and coach who was part of East Germany's gold medal-winning team at the 1976 Olympics.
</item 44>

<item 45>
Arthur James (footballer)
Arthur James (January 1855 – June 1911) was an English footballer who played as an outside right for Small Heath Alliance, later to become Birmingham City, from
the foundation of the club in 1875 until his career was ended by injury in 1887.
</item 45>

<item 46>
Jesus Paesch
Jesus Paesch (born 10 September 1986) is a football (soccer) player and member of the Aruba national football team. He has 2 caps for national team.
</item 46>

<item 47>
London
London's most popular sport is football and it has fourteen League football clubs, including five in the Premier League: Arsenal, Chelsea, Crystal Palace,
Tottenham Hotspur, and West Ham United. Among other professional teams based in London include Fulham, Queens Park Rangers, Millwall and Charlton Athletic. In
May 2012, Chelsea became the first London club to win the UEFA Champions League. Aside from Arsenal, Chelsea and Tottenham, none of the other London clubs have
ever won the national league title.
</item 47>

<item 48>
David Beckham
As the summer 2003 transfer window approached, Manchester United appeared keen to sell Beckham to Barcelona and the two clubs even announced that they reached a
deal for Beckham's transfer, but instead he joined reigning Spanish champions Real Madrid for €37 million on a four-year contract. Beckham was the latest
signing in the Galácticos era of global stars signed by club president Florentino Pérez every summer. The news came as a bitter blow to the newly elected
Barcelona president Joan Laporta, who based much of his presidential campaign on signing Beckham. Though announced in mid-June, the transfer was completed on 1
July 2003, making him the third Englishman to play for the club, after Laurie Cunningham and Steve McManaman. Following a successful medical on 2 July, Beckham
was unveiled in front of 500 accredited journalists from 25 countries at Real's basketball facility, where he was handed the famous white shirt by club legend
Alfredo Di Stéfano. Although Beckham had worn the number seven shirt for Manchester United and England, he was unable to wear it at Madrid as it was assigned to
club captain Raúl.
</item 48>

<item 49>
Ivor Cutler
In 2014 a new play, "The Beautiful Cosmos of Ivor Cutler", a co-production by Vanishing Point and National Theatre of Scotland, was performed.
</item 49>

<item 50>
Hamburg Sea Devils
The Hamburg Sea Devils were an American football team that played in NFL Europa from 2005 to 2007. They played their home games at Hamburg's Volksparkstadion
(also home to the German football team Hamburger SV). They played their first game on 2 April 2005 losing 24–23 to the Cologne Centurions (who were the newest
NFL Europe franchise before the Sea Devils). The Sea Devils' first win came in Week 3 of the 2005 season, with a 31–24 home victory over the then-struggling
Rhein Fire.
</item 50>

<item 51>
Sten Ziegler
Sten Hugo Ziegler (born 30 May 1950 in Copenhagen) is a Danish former football player who played for Hvidovre IF in Denmark and Roda JC and Ajax in the
Netherlands. He played 25 games and scored one goal for the Danish national team from 1971 to 1981, and represented Denmark at the 1972 Summer Olympics football
tournament.
</item 51>

<item 52>
List of Chelsea F.C. managers
Name Nat Tenure Honours Ted Drake England 1952 -- 1961 1955 First Division 1955 FA Charity Shield Tommy Docherty Scotland 1961 -- 1967 1965 Football League Cup
Dave Sexton England 1967 -- 1974 1970 FA Cup 1971 European Cup Winners' Cup John Neal England 1981 -- 1985 1984 Second Division John Hollins England 1985 --
1988 1986 Full Members Cup Bobby Campbell England 1988 -- 1991 1989 Second Division 1990 Full Members Cup Ruud Gullit Netherlands 1996 -- 1998 1997 FA Cup
Gianluca Vialli Italy 1998 -- 2000 1998 Football League Cup 1998 UEFA Cup Winners' Cup 1998 UEFA Super Cup 2000 FA Cup 2000 FA Charity Shield José Mourinho
Portugal 2004 -- 2007 2013 -- 2015 2005 Football League Cup 2005 Premier League 2005 FA Community Shield 2006 Premier League 2007 Football League Cup 2007 FA
Cup 2015 Football League Cup 2015 Premier League Guus
</item 52>

<item 53>
John Veitch (footballer)
John Gould Veitch (19 July 1869 – 3 October 1914) was an English amateur footballer, who played for the Corinthian club in the 1890s. He made one appearance for
England playing at inside left in 1894, in which he scored a hat trick.
</item 53>

<item 54>
John Holland Group
The John Holland Group is a construction, tunnelling, rail, building and services provider with operations in Australia, New Zealand, South East Asia and the
Middle East. Headquartered in Melbourne, it is a 100% owned subsidiary of China Communications Construction Company, a Chinese state owned enterprise.
</item 54>

<item 55>
FC Barcelona
In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the
Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season,
Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their
second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
</item 55>

<item 56>
1985 FA Cup Final
Late in the second half, Kevin Moran of Manchester United was sent off for a professional foul on Peter Reid, who was clean through on goal. He became the first
player to be dismissed in an FA Cup Final. Television cameras revealed that he had gone for the ball, and not for Peter Reid in the offending tackle. He was
later presented with the winner's medal that had at first been withheld. Had Everton won the match they would have completed an unprecedented Treble of League,
FA Cup and European Cup Winners' Cup.
</item 56>

<item 57>
West Ham United F.C.
Premier League: Home: 6 -- 0 v Barnsley 10 January 1998 Away: 5 -- 0 v Derby County 10 November 2007
</item 57>

<item 58>
George Hollis (footballer)
Born in Kenilworth, Warwickshire, Hollis deputised as Small Heath's goalkeeper for England international Chris Charsley, an amateur whose career in the
Birmingham City Police entailed his frequent absence from footballing duties. He made 49 appearances in all senior competitions, including 17 in Small Heath's
last season in the Football Alliance and 31 in their first two seasons in the Football League. In 1894, Hollis's amateur status was reinstated and he joined
Bournbrook F.C., retiring from the game in 1897.
</item 58>

<item 59>
Steve Bell (soccer)
Steve Bell (born January 7, 1975) is a retired American soccer midfielder who played professionally in the Continental Indoor Soccer League and USL A-League. He
is a play-by-play soccer broadcaster and sideline reporter for the Fox Soccer Channel.
</item 59>

<item 60>
Mohammad Ebrahimi
Mohammad Ebrahimi (born 1 November 1984) is an Iranian footballer who plays as a forward for Pars Jonoubi in the Persian Gulf Pro League
</item 60>

<item 61>
Hugo Casillas
Hugo Casillas (born December 8, 1981 in Guadalajara, Jalisco) is a Mexican soccer player who currently plays defense for Anaheim Bolts of the Professional Arena
Soccer League.
</item 61>

<item 62>
Manchester United F.C.
Following an eighth-place finish in the 1969–70 season and a poor start to the 1970–71 season, Busby was persuaded to temporarily resume managerial duties, and
McGuinness returned to his position as reserve team coach. In June 1971, Frank O'Farrell was appointed as manager, but lasted less than 18 months before being
replaced by Tommy Docherty in December 1972. Docherty saved Manchester United from relegation that season, only to see them relegated in 1974; by that time the
trio of Best, Law, and Charlton had left the club. The team won promotion at the first attempt and reached the FA Cup final in 1976, but were beaten by
Southampton. They reached the final again in 1977, beating Liverpool 2–1. Docherty was dismissed shortly afterwards, following the revelation of his affair with
the club physiotherapist's wife.Dave Sexton replaced Docherty as manager in the summer of 1977.
</item 62>

<item 63>
Gareth Southgate
He won the League Cup with both Aston Villa and Middlesbrough (in 1995 -- 96 and 2003 -- 04 respectively), and captained Crystal Palace to win the First
Division championship in 1993 -- 94. He also played in the 2000 FA Cup Final for Villa and the 2006 UEFA Cup Final for Middlesbrough. Internationally, Southgate
made 57 appearances for the England national team between 1995 and 2004, featuring in the 1998 FIFA World Cup and both the 1996 and 2000 European Championships.
His playing career ended in May 2006 at the age of 35, and after more than 500 league appearances.
</item 63>

<item 64>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 64>

<item 65>
Yasyn Khamid
Khamid is product of youth team systems of UFK Kharkiv. He spent 6 years played for FC Metalurh Donetsk Reserves and Youth Team and went on loan in the
Ukrainian First League club FC Stal Alchevsk. He made his debut for FC Stal entering as a second-half substitute against FC Zirka Kirovohrad on 26 July 2014 in
Ukrainian First League.
</item 65>

<item 66>
List of Chelsea F.C. managers
League Cup 2007 FA Cup 2015 Football League Cup 2015 Premier League Guus Hiddink Netherlands 2009 2015 -- 2016 2009 FA Cup Carlo Ancelotti Italy 2009 -- 2011
2009 FA Community Shield 2010 Premier League 2010 FA Cup Roberto Di Matteo Italy 2012 2012 FA Cup 2012 UEFA Champions League Rafael Benítez Spain 2012 -- 2013
2013 UEFA Europa League Antonio Conte Italy 2016 -- 2018 2017 Premier League 2018 FA Cup
</item 66>

<item 67>
Everton F.C.
Current manager, Roberto Martínez, is the fourteenth permanent holder of the position since it was established in 1939. There have also been four caretaker
managers, and before 1939 the team was selected by either the club secretary or by committee. The club's longest-serving manager has been Harry Catterick, who
was in charge of the team from 1961–73, taking in 594 first team matches. The Everton manager to win most domestic and international trophies is Howard Kendall,
who won two Division One championships, the 1984 FA Cup, the 1984 UEFA Cup Winners' Cup, and three Charity Shields.
</item 67>

<item 68>
Preki
Born in Serbia, Preki played briefly for Red Star Belgrade in the old Yugoslav First League after coming from FK Čukarički Stankom where he played in their
youth team. In the summer of 1985, the Tacoma Stars head coach Bob McNab spotted Preki at an indoor tournament in Belgrade. McNab signed Preki. He played five
seasons for the Stars. During those years, he was a three-time First Team All Star, the 1988 and 1989 All Star Game MVP, led the league in assists in 1988 and
scoring in 1989 and was the 1989 MISL MVP. During the summer of 1989, Preki began to consider becoming a U.S. citizen and returning to the outdoor game in order
to make himself eligible for the U.S. national team. He played one season for Råslätts SK in Sweden in 1990. The Stars released Preki in July 1990 as part of a
salary reduction move. In August, he signed with the St. Louis Storm. He played two seasons in St.
</item 68>

<item 69>
Everton F.C.
The club also owned and operated a professional basketball team, by the name of Everton Tigers, who compete in the elite British Basketball League. The team was
launched in the summer of 2007 as part of the clubs' Community programme, and play their home games at the Greenbank Sports Academy. The team was an amalgam of
the Toxteth Tigers community youth programme which started in 1968. The team quickly became one of the most successful in the league winning the BBL Cup in 2009
and the play-offs in 2010. However Everton withdrew funding before the 2010–11 season and the team was re launched as the Mersey Tigers.
</item 69>

<item 70>
Malcolm Beard
He spent the vast majority of his playing career at Birmingham City, for whom he made 405 appearances in all competitions. He joined the club as an amateur in
1957 when he left school, and turned professional in May 1959. He also played for Aston Villa and in non-league football for Atherstone Town. He went on to
coach in England and abroad, and was employed as chief scout by Leicester City and Aston Villa. He was capped for England at youth level.
</item 70>

<item 71>
Sam Small
Samuel John Small (15 May 1912 – 19 December 1993) was an English footballer who played as a centre-forward in the Football League for Birmingham, West Ham
United and Brighton & Hove Albion.
</item 71>

<item 72>
Andy Barclay
Andy Barclay Child's Play character Andy in Child's Play 2 First appearance Child's Play Created by Don Mancini Portrayed by Alex Vincent (1 - 2, 6 - 7) Justin
Whalin (3) Information Full name Andrew William Barclay Gender Male Family Karen Barclay (mother) Mr. Barclay (deceased father) Michael Norris (stepfather) Kyle
(foster sister) Phil Simpson (deceased foster father) Joanne Simpson (deceased foster mother) Nationality American
</item 72>

<item 73>
Jeff Yorga
Jeff Yorga (born October 31, 1981 in Moose Jaw, Saskatchewan) was a Canadian Football League offensive lineman for the Toronto Argonauts. He was signed as a
free agent by the Argonauts on February 21, 2006. Prior to joining the Argonauts, Yorga played for the University of Regina Rams and the Regina Thunder.
</item 73>

<item 74>
Steven Gerrard
Steven Gerrard MBE Gerrard lining up for England at UEFA Euro 2012 Full name Steven George Gerrard Date of birth (1980 - 05 - 30) 30 May 1980 (age 37) Place of
birth Whiston, England Height 6 ft 0 in (1.83 m) Playing position Midfielder Youth career 1989 -- 1998 Liverpool Senior career * Years Team Apps (Gls) 1998 --
2015 Liverpool 504 (120) 2015 -- 2016 LA Galaxy 34 (5) Total 538 (125) National team 1999 -- 2000 England U21 (1) 2000 -- 2014 England 114 (21) Teams managed
2017 -- Liverpool U18s * Senior club appearances and goals counted for the domestic league only.
</item 74>

<item 75>
Krystian Pearce
Pearce began his football career with Birmingham City, but never played for their first team. He spent time on loan at Notts County, with whom he made his debut
in the English Football League, Port Vale, Scunthorpe United and Peterborough United before leaving Birmingham permanently for Huddersfield Town in 2010. He
returned to Notts County later that year, and had a spell on loan at Barnet in 2012 before signing for Torquay United in 2013. He spent two seasons with
Torquay, moving on to Mansfield Town in 2015.
</item 75>

<item 76>
Ali Asghar Modir Roosta
Modir Roosta is a former member of Iran national football team. He was also a Futsal player and appeared for Iran national futsal team at the FIFA Futsal World
Cup 1992.
</item 76>

<item 77>
Ray Snowball
Raymond Snowball (born 10 March 1932) is an English former amateur footballer who played as a goalkeeper in the Football League for Darlington. He is better
known for his achievements while playing for Crook Town, with whom he won three FA Amateur Cups, in 1959, 1962 and 1964.
</item 77>

<item 78>
Second City derby
Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small
Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League
Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League
Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup
1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,
</item 78>

<item 79>
Silvio Vella
Silvio Vella (born 8 February 1967 in Toronto) was a professional footballer who played for Rabat Ajax and Hibernians as a defender. He is currently the head
coach of Rabat Ajax.
</item 79>

<item 80>
Jamie Ward
Jamie John Ward (born 12 May 1986) is an English-born Northern Irish professional footballer who plays as a striker or a winger. Born in Birmingham he began his
career with his home-town club Aston Villa but failed to break into the first team and following a spell on loan at Stockport County he joined Torquay United.
From there Ward had signed first for Chesterfield and then Sheffield United before joining Derby County in 2011 and later Nottingham Forest in 2015. Qualifying
through his grandfather, he plays for the Northern Ireland national team.
</item 80>

<item 81>
Winston Foster
Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three
seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961
Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept
his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before
making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent
one season as Bromsgrove's assistant manager.
</item 81>

<item 82>
William Wilkinson (footballer)
William H. Wilkinson was a footballer who made 29 appearances in the Football League playing for Rotherham Town and Lincoln City in the 1890s. A goalkeeper, he
also played non-league football for South Shore, Chatham and Gravesend United.
</item 82>

<item 83>
David Bascome
David Bascome started his First Division soccer career at the age of 16 with North Village Rams in Bermuda. At 20 years of age, he signed his first professional
contract with the Harrisburg Heat of the National Professional Soccer League, USA. After 13 seasons of professional indoor soccer, Bascome won his first
Championship during his 2003–2004 campaign with the Baltimore Blast.
</item 83>

<item 84>
Frederick de Houtman
Frederick de Houtman (1571 – 21 October 1627), or Frederik de Houtman, was a Dutch explorer who sailed along the Western coast of Australia en route to Batavia,
known today as Jakarta in Indonesia. He made observations of the southern stars and possibly contributed to the creation of 12 new southern constellations.
</item 84>

<item 85>
Currie Cup
Sir Donald was clear with his instructions -- hand this trophy over to the team in South Africa that gives you the best game; and after a spirited display where
the unbeaten British Lions narrowly won 3 - 0, Griqualand West became the first ever holders of the Currie Cup. They then handed the trophy over to the South
African rugby board and it became the floating trophy for the Currie Cup competition. The inaugural Currie Cup tournament was thus held in 1892 with Western
Province earning the honour of holding it aloft as the first official winners.
</item 85>

<item 86>
Scott Lamphear
Scott Lamphear is a retired American soccer defender and coach. He was a 1995 first team All American and the team MVP on the 1995
</item 86>

<item 87>
A.C. Milan
1968 -- 69, 1988 -- 89, 1989 -- 90, 1993 -- 94, 2002 -- 03, 2006 -- 07 UEFA Cup Winners' Cup 1967 -- 68, 1972 -- 73 UEFA Super Cup 5 1989, 1990, 1994, 2003,
2007 Worldwide Intercontinental Cup 1969, 1989, 1990 FIFA Club World Cup 2007
</item 87>

<item 88>
Lodewijk Asscher
Asscher worked as a researcher at the University of Amsterdam from 1996 until 2002. He was elected as a Municipal councillor of Amsterdam on 8 March 2002, he
became the Parliamentary leader of the Labour Party in the Municipal council on 3 April 2004. He worked as a associate professor of Intellectual property law at
the University of Amsterdam from 1 May 2002 until 1 May 2006. Asscher was the Lijsttrekker (top candidate) for the Labour Party in the 2006 municipal election
and became Deputy Mayor and Alderman on 26 April 2006. Following the resignation of Mayor of Amsterdam Job Cohen to run for the Labour Party leadership for the
election of 2010, Asscher as Deputy Mayor served as acting Mayor of Amsterdam from 12 March 2010 until 7 July 2010. After the election of 2012 Asscher was
appointed as Deputy Prime Minister and Minister of Social Affairs and Employment in the Cabinet Rutte II, serving from 5 November 2012 until 26 October 2017.
</item 88>

<item 89>
Centro Social Deportivo Barber
Sport Voetbal Centro Social Deportivo Barber is a Curaçao football team located in WestPunt municipality Barber, and playing in the Curaçao League First
Division.
</item 89>

<item 90>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 90>

<item 91>
Michail Antonio
Michail Gregory Antonio (born 28 March 1990) is an English professional footballer who plays as a winger for Premier League club West Ham United.
</item 91>

<item 92>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 92>

<item 93>
Reece Conca
Reece Conca (born 12 August 1992) is a professional Australian rules footballer who plays for the Fremantle Football Club in the Australian Football League
(AFL). Drafted by the Richmond Football Club with the sixth overall pick in the 2010 AFL National Draft, Conca played 104 games across eight seasons with the
club before moving to Fremantle as a free agent ahead of the 2019 season.
</item 93>

<item 94>
Ariyana Gostar Kish F.C.
They competed in the 2010–11 Iran Football's 2nd Division. In 2011, the license of the club in 2nd Division League was bought by Badr Hormozgan.
</item 94>

<item 95>
Manchester United F.C. in European football
After their Champions League wins in 1999 and 2008, Manchester United also competed as UEFA's representatives at the 2000 FIFA Club World Championship and the
2008 FIFA Club World Cup. They were knocked out of the 2000 tournament at the group stage, but went on to win the 2008 competition, becoming the first English
side to do so.
</item 95>

<item 96>
Newcastle United F.C.
Under Harvey, the club qualified for European competition for the first time after a good run in the 1967 -- 68 season and the following year won the 1969
Inter-Cities Fairs Cup Final, triumphing 6 -- 2 over two legs against Hungary's Újpest in the final.
</item 96>

<item 97>
Frans Ananias
Frans Ananias (born 1 December 1972) is a retired Namibian footballer. He competed for the Namibia national football team from 1996–1998, including the 1998
African Cup of Nations.
</item 97>

<item 98>
1923 FA Cup Final
The 1923 FA Cup Final was an association football match between Bolton Wanderers and West Ham United on 28 April 1923 at the original Wembley Stadium in London.
The showpiece match of English football's primary cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the first
football match to be played at Wembley Stadium. King George V was in attendance to present the trophy to the winning team.
</item 98>

<item 99>
Mido (footballer)
Mido started his career with Zamalek in Egypt in 1999. He left the club for Gent of Belgium in 2000, where he won the Belgian Ebony Shoe. This led to a move to
Dutch side Ajax in 2001, from where he joined Celta Vigo on loan in 2003. His next destination was Marseille in France and he left them for Italian side Roma in
2004. He joined English side Tottenham Hotspur on an 18 - month loan in 2005 and eventually joined the club permanently in 2006. He left the club in 2007 to
join Middlesbrough, from whom he joined Wigan Athletic, Zamalek, West Ham United and Ajax on loan. In 2011, he rejoined Zamalek, before joining Barnsley in
2012. He also played for Egypt 51 times, scoring 20 goals. Mido retired from football in June 2013.
</item 99>

<item 100>
History of Chelsea F.C.
The 1963 -- 72 seasons saw Chelsea regularly challenge for honours for the first time, although they often narrowly missed out. The League Cup was won in 1965,
the FA Cup in 1970 and the UEFA Cup Winners' Cup in 1971; they were also FA Cup runners - up in 1967 and League Cup runners - up in 1972. Several problems over
the next decade, principally the debt burden caused by an ambitious attempt to redevelop Stamford Bridge, brought the club to the brink of extinction, before a
revival under John Neal in the mid-1980s saw the club win the Second Division title and ultimately re-establish itself in the top flight.
</item 100>
=== END ITEM id=6aad68834d936c8d ===

=== ITEM id=4853b944de6ea48c ===
Gold sentences and facts:
Sentence 0: Melissa & Joey Genre Sitcom Created by David Kendall Bob Young Starring Melissa Joan Hart Joey Lawrence Taylor Spreitler Nick Robinson Theme music composer Joey Lawrence & Matthew Gerrard Opening theme ``Stuck With Me '', performed by Joey Lawrence Composer (s) Danny Lux Michael Reola Country of origin United States Original language (s) English No. of seasons No. of episodes 104 (list of episodes) Production Executive producer (s) David Kendall Bob Young Melissa Joan Hart Joey Lawrence Paula Hart John Ziffren Seth Kurland Producer (s) Ken Ornstein Sarah Jane Cunningham Suzie V. Freeman David Hartle Brenda Hsueh Camera setup Multi-camera Running time 22 minutes Production company (s) Hartbreak Films JL Veritas ABC Family Original Productions Distributor Disney -- ABC Domestic Television Release Original network ABC Family Picture format HDTV 1080i Audio format Dolby Digital 5.1 Original release August 17, 2010 (2010 - 08 - 17) -- August 5, 2015 (2015 - 08 - 05) External links Official website freeform.go.com/shows/melissa-joey
  Fact 0.0: Melissa & Joey is a sitcom
  Fact 0.1: Melissa & Joey was created by David Kendall and Bob Young
  Fact 0.2: Melissa & Joey stars Melissa Joan Hart, Joey Lawrence, Taylor Spreitler, and Nick Robinson
  Fact 0.3: The theme music of Melissa & Joey was composed by Joey Lawrence and Matthew Gerrard
  Fact 0.4: The opening theme of Melissa & Joey is 'Stuck With Me', performed by Joey Lawrence
  Fact 0.5: The composers of Melissa & Joey's music are Danny Lux and Michael Reola
  Fact 0.6: Melissa & Joey originated in the United States
  Fact 0.7: Melissa & Joey's original language is English
  Fact 0.8: Melissa & Joey has 104 episodes
  Fact 0.9: The executive producers of Melissa & Joey include David Kendall, Bob Young, Melissa Joan Hart, Joey Lawrence, Paula Hart, John Ziffren, and Seth Kurland
  Fact 0.10: The producers of Melissa & Joey include Ken Ornstein, Sarah Jane Cunningham, Suzie V. Freeman, David Hartle, and Brenda Hsueh
  Fact 0.11: Melissa & Joey uses a multi-camera setup
  Fact 0.12: Each episode of Melissa & Joey runs 22 minutes
  Fact 0.13: Melissa & Joey's production companies are Hartbreak Films, JL Veritas, and ABC Family Original Productions
  Fact 0.14: Melissa & Joey is distributed by Disney-ABC Domestic Television
  Fact 0.15: Melissa & Joey originally aired on ABC Family
  Fact 0.16: Melissa & Joey is presented in HDTV 1080i picture format
  Fact 0.17: Melissa & Joey's audio format is Dolby Digital 5.1
  Fact 0.18: Melissa & Joey was originally released from August 17, 2010 to August 5, 2015
  Fact 0.19: Melissa & Joey's official website is freeform.go.com/shows/melissa-joey
Sentence 1: Pulse is a 1988 American science-fiction horror film written and directed by Paul Golding, drawing influence from previous works of science fiction and horror, and starring Cliff De Young, Roxanne Hart, Joseph Lawrence, and Matthew Lawrence. The film's title refers to a highly aggressive and intelligent pulse of electricity that terrorizes the occupants of a suburban house in Los Angeles, California. The film was produced through Columbia Pictures and the Aspen Film Society and distributed by Columbia Pictures. The titular Pulse and its accompanying elements were designed by Cinema Research.
  Fact 1.0: Pulse is a 1988 American science-fiction horror film
  Fact 1.1: Pulse was written and directed by Paul Golding
  Fact 1.2: Pulse draws influence from previous works of science fiction and horror
  Fact 1.3: Pulse stars Cliff De Young, Roxanne Hart, Joseph Lawrence, and Matthew Lawrence
  Fact 1.4: The title Pulse refers to a highly aggressive and intelligent pulse of electricity
  Fact 1.5: The pulse of electricity in Pulse terrorizes the occupants of a suburban house in Los Angeles, California
  Fact 1.6: Pulse was produced through Columbia Pictures and the Aspen Film Society
  Fact 1.7: Pulse was distributed by Columbia Pictures
  Fact 1.8: The titular Pulse and its accompanying elements were designed by Cinema Research

Retrieved items:
<item 1>
Melissa Reeves
Melissa Reeves Reeves (left) with Ty Treadway in 2010 Melissa Brennan (1967 - 03 - 14) March 14, 1967 (age 50) Eatontown, New Jersey, U.S. Other names Melissa
Brennan Missy Brennan Melissa B. Reeves Melissa Brennan Reeves Missy Reeves Occupation Actress Years active 1983 -- present Spouse (s) Scott Reeves (m. 1990)
Children
</item 1>

<item 2>
Joey Johnson (Days of Our Lives)
Joey Johnson is a fictional character from Days of Our Lives, an American soap opera on the NBC network, currently portrayed by James Lastovic. Introduced in
2008, Joey was created by head writers Dena Higley and Victor Gialanella as the youngest child of supercouple, Steve ``Patch ''Johnson and Kayla Brady (Stephen
Nichols and Mary Beth Evans). The role was originated by siblings Brody and Jonas -- who vacated the role in 2009 when the character was written out. Child
actor, Jadon Wells appeared in the role of Joey on a recurring basis from 2012 to 2014. In 2015, the character was rapidly aged to 16 when Lastovic stepped into
the role. Joey returns having skipped out on boarding school suffering from abandonment issues. It is later revealed that Joey has secretly been conspiring with
Ava Vitali (Tamara Braun) to orchestrate Patch and Kayla's reunion. Unbeknownst to Joey, Ava is his father's ex-lover and has caused quite a bit of trouble for
Kayla and the rest of the Brady family.
</item 2>

<item 3>
List of Melissa & Joey episodes
"Melissa & Joey" is an American television sitcom starring Melissa Joan Hart and Joey Lawrence. The series revolves around Melanie "Mel" Burke (Hart), an
up-and-coming local politician who hires Joseph "Joe" Longo (Lawrence), a recently divorced commodities broker, as the nanny for her niece and nephew. The
series premiered on August 17, 2010 on ABC Family.
</item 3>

<item 4>
Joshua Gomez
Joshua Eli Gomez (born November 20, 1975) is an American actor best known for his role as Morgan Grimes on "Chuck". He is the younger brother of actor Rick
Gomez. Gomez appeared in a recurring role in the CBS series "Without a Trace" as computer tech James Mackeroy. He appeared in a series of IBM commercials, a
series of Wendy's commercials (Ranch Tooth), and a commercial for Garmin. He also made a cameo on "Freddy's Nightmares". He played Sammy Stinger in "Bring It On
Again", 2004.
</item 4>

<item 5>
Saturday Night Live (season 5)
To keep the show going, Lorne Michaels upgraded many of the show's writers to featured cast member status: Peter Aykroyd (Dan's brother), Jim Downey, Brian
Doyle-Murray (Bill's brother), Don Novello, Tom Schiller and Alan Zweibel. Band leader Paul Shaffer also joined the cast, becoming the first person from the
"SNL" band to become a cast member. Harry Shearer joined the show as a featured cast member and was promoted to repertory status during the season.
</item 5>

<item 6>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 6>

<item 7>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 7>

<item 8>
Melissa & Joey
Melissa & Joey Genre Sitcom Created by David Kendall Bob Young Starring Melissa Joan Hart Joey Lawrence Taylor Spreitler Nick Robinson Theme music composer Joey
Lawrence & Matthew Gerrard Opening theme ``Stuck With Me '', performed by Joey Lawrence Composer (s) Danny Lux Michael Reola Country of origin United States
Original language (s) English No. of seasons No. of episodes 104 (list of episodes) Production Executive producer (s) David Kendall Bob Young Melissa Joan Hart
Joey Lawrence Paula Hart John Ziffren Seth Kurland Producer (s) Ken Ornstein Sarah Jane Cunningham Suzie V. Freeman David Hartle Brenda Hsueh Camera setup
Multi-camera Running time 22 minutes Production company (s) Hartbreak Films JL Veritas ABC Family Original Productions Distributor Disney -- ABC Domestic
Television Release Original network ABC Family Picture format HDTV 1080i Audio format Dolby Digital 5.1 Original release August 17, 2010 (2010 - 08 - 17) --
August 5, 2015 (2015 - 08 - 05) External links Official website freeform.go.com/shows/melissa-joey
</item 8>

<item 9>
Joey (Concrete Blonde song)
``Joey ''is the ninth track from Concrete Blonde's third and most successful album Bloodletting. The song was released in 1990 and was written and sung by
Johnette Napolitano. One interpretation is that the song is about a photographer (Joey Mas) who is in love with alcohol. Napolitano mentioned in her book Rough
Mix that the song was written about her relationship with Marc Moreland of the band Wall of Voodoo (who would eventually die of kidney failure following a liver
transplant). The song was written in a cab on the way to a photo studio in Philadelphia; it was the last vocal recorded on the album due to Napolitano's
reluctance to record the lyrics, which were hard for her to deal with.
</item 9>

<item 10>
Melissa & Joey
Melissa & Joey is an American sitcom television series starring Melissa Joan Hart and Joey Lawrence that aired for four seasons between 2010 and 2015 on ABC
Family (now Freeform). The series follows local politician Mel Burke (Hart) and Joe Longo (Lawrence), whom Mel hires to look after her niece Lennox Scanlon
(Taylor Spreitler) and nephew Ryder Scanlon (Nick Robinson) after a Ponzi scheme leaves Joe broke.
</item 10>
=== END ITEM id=4853b944de6ea48c ===
