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

This file has 6 items.

=== ITEM id=62cd2d06e5997ae0 ===
Gold sentences and facts:
Sentence 0: At Madison Square Garden, New Yorkers can watch the New York Knicks play NBA basketball, while the New York Liberty play in the WNBA. The Barclays Center in Brooklyn is home to the Brooklyn Nets NBA basketball team. The Nets began playing in Brooklyn in 2012, the first major professional sports team to play in the historic borough in half a century. Before the merger of the defunct American Basketball Association with the NBA during the 1976 -- 1977 season, the New York Nets, who shared the same home stadium (Nassau Veterans Memorial Coliseum) on Long Island with the NHL's New York Islanders, were a two - time champion in the ABA and starred the famous Hall of Fame forward Julius Erving. During the first season of the merger (1976 -- 77), the Nets continued to play on Long Island, although Erving's contract had by then been sold to the Philadelphia 76ers. The Nets transferred to New Jersey then next season and became known as the New Jersey Nets, and later moved to Brooklyn prior to the 2012 -- 2013 NBA season.
  Fact 0.0: At Madison Square Garden, New Yorkers can watch the New York Knicks play NBA basketball.
  Fact 0.1: At Madison Square Garden, New Yorkers can watch the New York Liberty play in the WNBA.
  Fact 0.2: The Barclays Center in Brooklyn is home to the Brooklyn Nets NBA basketball team.
  Fact 0.3: The Nets began playing in Brooklyn in 2012.
  Fact 0.4: The Nets were the first major professional sports team to play in the historic borough of Brooklyn in half a century.
  Fact 0.5: The American Basketball Association was defunct before its merger with the NBA during the 1976-1977 season.
  Fact 0.6: Before the merger, the New York Nets shared the home stadium Nassau Veterans Memorial Coliseum on Long Island with the NHL's New York Islanders.
  Fact 0.7: The New York Nets were a two-time champion in the ABA.
  Fact 0.8: The New York Nets starred the Hall of Fame forward Julius Erving.
  Fact 0.9: During the first season of the merger (1976-77), the Nets continued to play on Long Island.
  Fact 0.10: During the first season of the merger, Erving's contract had by then been sold to the Philadelphia 76ers.
  Fact 0.11: The Nets transferred to New Jersey the next season.
  Fact 0.12: The Nets became known as the New Jersey Nets.
  Fact 0.13: The New Jersey Nets later moved to Brooklyn prior to the 2012-2013 NBA season.
Sentence 1: Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
  Fact 1.0: Jim Foster was a promotions manager with the National Football League.
  Fact 1.1: Jim Foster conceived of indoor football while watching an indoor soccer match at Madison Square Garden in 1981.
  Fact 1.2: While at the game, Jim Foster wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay.
  Fact 1.3: Jim Foster presented the idea to a few friends at the NFL offices, where he received praise and encouragement for his concept.
  Fact 1.4: After solidifying the rules and a business plan, and supplemented with sketches by a professional artist, Jim Foster presented his idea to various television networks.
  Fact 1.5: Jim Foster reached an agreement with NBC for a "test game."

Retrieved items:
<item 1>
New York Rangers
The New York Rangers are a professional ice hockey team based in New York City. They are members of the Metropolitan Division of the Eastern Conference of the
National Hockey League (NHL). The team plays its home games at Madison Square Garden, located in the borough of Manhattan. The Rangers are one of three NHL
franchises in the New York metropolitan area, along with the New Jersey Devils and New York Islanders. The club is also one of the oldest teams in the NHL,
having joined in 1926 as an expansion franchise. They are part of the group of teams referred to as the Original Six, along with the Boston Bruins, Chicago
Blackhawks, Detroit Red Wings, Montreal Canadiens and Toronto Maple Leafs. The Rangers were the first NHL franchise in the United States to win the Stanley Cup,
which they have done four times, most recently in 1993 -- 94.
</item 1>

<item 2>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 2>

<item 3>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 3>

<item 4>
2017 Arena Football League season
The 2017 Arena Football League season is the 30th season in the history of the Arena Football League (AFL). Prior to the start of the season, the league
contracted to five teams. The 14 - game regular season began on April 7, 2017, when the two new teams, the Baltimore Brigade and the Washington Valor, faced off
in the Verizon Center, and ended on August 5, 2017, when the Tampa Bay Storm lost against the Philadelphia Soul.
</item 4>

<item 5>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 5>

<item 6>
New York City
New York City is home to the headquarters of the National Football League, Major League Baseball, the National Basketball Association, the National Hockey
League, and Major League Soccer. The New York metropolitan area hosts the most sports teams in these five professional leagues. Participation in professional
sports in the city predates all professional leagues, and the city has been continuously hosting professional sports since the birth of the Brooklyn Dodgers in
1882. The city has played host to over forty major professional teams in the five sports and their respective competing leagues, both current and historic. Four
of the ten most expensive stadiums ever built worldwide (MetLife Stadium, the new Yankee Stadium, Madison Square Garden, and Citi Field) are located in the New
York metropolitan area. Madison Square Garden, its predecessor, as well as the original Yankee Stadium and Ebbets Field, are some of the most famous sporting
venues in the world, the latter two having been commemorated on U.S. postage stamps.
</item 6>

<item 7>
The Bronx
The Bronx is the home of the New York Yankees of Major League Baseball. The original Yankee Stadium opened in 1923 on 161st Street and River Avenue, a year that
saw the Yankees bring home their first of 27 World Series Championships. With the famous facade, the short right field porch and Monument Park, Yankee Stadium
has been home to many of baseball's greatest players including Babe Ruth, Lou Gehrig, Joe DiMaggio, Whitey Ford, Yogi Berra, Mickey Mantle, Reggie Jackson,
Derek Jeter and Mariano Rivera.
</item 7>

<item 8>
Sports in the New York metropolitan area
At Madison Square Garden, New Yorkers can watch the New York Knicks play NBA basketball, while the New York Liberty play in the WNBA. The Barclays Center in
Brooklyn is home to the Brooklyn Nets NBA basketball team. The Nets began playing in Brooklyn in 2012, the first major professional sports team to play in the
historic borough in half a century. Before the merger of the defunct American Basketball Association with the NBA during the 1976 -- 1977 season, the New York
Nets, who shared the same home stadium (Nassau Veterans Memorial Coliseum) on Long Island with the NHL's New York Islanders, were a two - time champion in the
ABA and starred the famous Hall of Fame forward Julius Erving. During the first season of the merger (1976 -- 77), the Nets continued to play on Long Island,
although Erving's contract had by then been sold to the Philadelphia 76ers. The Nets transferred to New Jersey then next season and became known as the New
Jersey Nets, and later moved to Brooklyn prior to the 2012 -- 2013 NBA season.
</item 8>

<item 9>
Arena Football League
Plans for arena football were put on hold in 1982 as the United States Football League was launched. Foster left the NFL to accept a position in the USFL. He
eventually became executive vice-president with the Chicago Blitz, where he returned to his concept of arena football. In 1983, he began organizing the test
game in his spare time from his job with the Blitz. By 1985, the USFL had ceased football operations and he began devoting all his time to arena football, and
on April 27, 1986, his concept was realized when the test game was played.
</item 9>

<item 10>
Yankee Stadium
Yankee Stadium is a stadium located in the Concourse neighborhood of the Bronx in New York City. It serves as the home ballpark for the New York Yankees of
Major League Baseball (MLB), and is also the home park for New York City FC of Major League Soccer (MLS). The $2.3 billion stadium, built with $1.2 billion in
public subsidies, replaced the original Yankee Stadium in 2009. It is located one block north of the original, on the 24 - acre (9.7 ha) former site of Macombs
Dam Park; the 8 - acre (3.2 ha) site of the original stadium is now a public park called Heritage Field.
</item 10>
=== END ITEM id=62cd2d06e5997ae0 ===

=== ITEM id=d38567f619dbffb1 ===
Gold sentences and facts:
Sentence 0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 0.0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015.
  Fact 0.1: The Republicans had not controlled the Senate since January 2007.
  Fact 0.2: The Republicans needed a net gain of at least six seats to obtain a majority.
  Fact 0.3: The Republicans held all of their seats.
  Fact 0.4: The Republicans gained nine Democratic-held seats.
  Fact 0.5: Republicans defeated five Democratic incumbents.
Sentence 1: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the 109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the 71st Congress of 1929 -- 1931.
  Fact 1.0: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government.
  Fact 1.1: The One Hundred Fourteenth United States Congress was composed of the United States Senate and the United States House of Representatives.
  Fact 1.2: The One Hundred Fourteenth United States Congress met in Washington, D.C. from January 3, 2015, to January 3, 2017.
  Fact 1.3: The One Hundred Fourteenth United States Congress met during the final two full years of Barack Obama's presidency.
  Fact 1.4: The 2014 elections gave the Republicans control of the Senate and control of both houses of Congress.
  Fact 1.5: The 2014 elections gave the Republicans control of the Senate and both houses of Congress for the first time since the 109th Congress.
  Fact 1.6: The One Hundred Fourteenth United States Congress had 248 seats in the House of Representatives.
  Fact 1.7: The One Hundred Fourteenth United States Congress had 54 seats in the Senate.
  Fact 1.8: The One Hundred Fourteenth United States Congress began with the largest Republican majority since the 71st Congress of 1929–1931.
Sentence 2: The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster, requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin their duties.
  Fact 2.0: The heads of the executive departments and all other federal agency heads are nominated by the President.
  Fact 2.1: The heads of the executive departments and other federal agency heads are presented to the Senate for confirmation or rejection by a simple majority.
  Fact 2.2: Before the use of the 'nuclear option' during the 113th US Congress, nominees could have been blocked by filibuster.
  Fact 2.3: Before the use of the 'nuclear option' during the 113th US Congress, a filibuster required cloture to be invoked by a supermajority to further consideration.
  Fact 2.4: If approved, the heads of the executive departments and federal agency heads receive their commission scroll.
  Fact 2.5: If approved, the heads of the executive departments and federal agency heads are sworn in.
  Fact 2.6: If approved, the heads of the executive departments and federal agency heads then begin their duties.

Retrieved items:
<item 1>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 1>

<item 2>
Powers of the United States Congress
The Constitution also gives Congress an important role in national defense, including the exclusive power to declare war, to raise and maintain the armed
forces, and to make rules for the military. Some critics charge that the executive branch has usurped Congress's Constitutionally - defined task of declaring
war. While historically presidents initiated the process for going to war, they asked for and received formal war declarations from Congress for the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I, and World War II, although President Theodore Roosevelt's military move into Panama
in 1903 did not get Congressional assent. Presidents have initiated war without Congressional war declarations; Truman called the Korean War a ``police action
''and the Vietnam War lasted over a decade without a declaration of war. In 1970, Time magazine noted:`` All told, it has been calculated, U.S. presidents have
ordered troops into position or action without a formal congressional declaration a total of 149 times'' before 1970.
</item 2>

<item 3>
111th United States Congress
The One Hundred Eleventh United States Congress was a meeting of the legislative branch of the United States federal government from January 3, 2009, until
January 3, 2011. It began during the last two weeks of the George W. Bush administration, with the remainder spanning the first two years of Barack Obama's
presidency. It was composed of the Senate and the House of Representatives. The apportionment of seats in the House was based on the 2000 U.S. Census. In the
November 4, 2008, elections, the Democratic Party increased its majorities in both chambers, giving President Obama a Democratic majority in the legislature for
the first two years of his presidency. A new delegate seat was created for the Northern Mariana Islands. The 111th Congress had the most experienced members in
history: at the start of the 111th Congress, the average member of the House had served 10.3 years, while the average Senator had served 13.4 years. This
Congress has been considered one of the most productive Congresses in history in terms of legislation passed since the 89th Congress, during Lyndon B. Johnson's
Great Society.
</item 3>

<item 4>
Appropriation bill
According to the Origination Clause of the United States Constitution, all bills for raising revenue, generally tax bills, must originate in the House of
Representatives, similar to the Westminster system requirement that all money bills originate in the lower house. Traditionally, though, appropriation bills
also originate in the House of Representatives. House appropriations bills begin with ``H.R. '', meaning`` House of Representatives''. In reference to revenue
bills, the Constitution also states that the ``Senate may propose or concur with Amendments as on other Bills. ''As with revenue bills, the Senate and House
each drafts and considers its own appropriation bill. The Senate then`` cuts - and - pastes,'' substituting the language of its version of a particular
appropriation bill for the language of the House bill, then agrees to the bill as amended.
</item 4>

<item 5>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 5>

<item 6>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 6>

<item 7>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 7>

<item 8>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 8>

<item 9>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 9>

<item 10>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 10>

<item 11>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 11>

<item 12>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 12>

<item 13>
Separation of powers under the United States Constitution
Executive power is vested, with exceptions and qualifications, in the President. By law (Section 2.) the president becomes the Commander in Chief of the Army
and Navy, Militia of several states when called into service, has power to make treaties and appointments to office "with the Advice and Consent of the Senate,"
receive Ambassadors and Public Ministers, and "take care that the laws be faithfully executed" (Section 3.) By using these words, the Constitution does not
require the president to personally enforce the law; rather, officers subordinate to the president may perform such duties. The Constitution empowers the
president to ensure the faithful execution of the laws made by Congress and approved by the President. Congress may itself terminate such appointments, by
impeachment, and restrict the president. Bodies such as the War Claims Commission, the Interstate Commerce Commission and the Federal Trade Commission—all
quasi-judicial—often have direct Congressional oversight.
</item 13>

<item 14>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 14>

<item 15>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 15>

<item 16>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 16>

<item 17>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 17>

<item 18>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 18>

<item 19>
115th United States Congress
The One Hundred Fifteenth United States Congress is the current meeting of the legislative branch of the United States federal government, composed of the
Senate and the House of Representatives. It meets in Washington, D.C. from January 3, 2017, to January 3, 2019, during the final weeks of the Obama presidency
and the first two years of Donald Trump's presidency. The November 2016 elections maintained Republican control of both the House and Senate.
</item 19>

<item 20>
44th United States Congress
The Forty-fourth United States Congress was a meeting of the legislative branch of the United States federal government, consisting of the United States Senate
and the United States House of Representatives. It met in Washington, D.C. from March 4, 1875, to March 4, 1877, during the seventh and eighth years of Ulysses
S. Grant's presidency. The apportionment of seats in the House of Representatives was based on the Ninth Census of the United States in 1870. For the first time
since the American Civil War, the House had a Democratic majority. The Senate maintained a Republican majority.
</item 20>
=== END ITEM id=d38567f619dbffb1 ===

=== ITEM id=9ed846ff2b99e2bb ===
Gold sentences and facts:
Sentence 0: "Pyrrhic victory" is named after King Pyrrhus of Epirus, whose army suffered irreplaceable casualties in defeating the Romans at the Battle of Heraclea in 280 BC and the Battle of Asculum in 279 BC, during the Pyrrhic War. After the latter battle, Plutarch relates in a report by Dionysius:
  Fact 0.0: "Pyrrhic victory" is named after King Pyrrhus of Epirus.
  Fact 0.1: King Pyrrhus's army suffered irreplaceable casualties in defeating the Romans at the Battle of Heraclea in 280 BC.
  Fact 0.2: King Pyrrhus's army suffered irreplaceable casualties in defeating the Romans at the Battle of Asculum in 279 BC.
  Fact 0.3: Both the Battle of Heraclea and the Battle of Asculum were fought during the Pyrrhic War.
  Fact 0.4: After the Battle of Asculum, Plutarch relates a report by Dionysius:
Sentence 1: He wrote a history of the Diadochi and their descendants, encompassing the period from the death of Alexander to the war with Pyrrhus (323–272 BC), which is one of the chief authorities used by Diodorus Siculus (xviii.–xx.) and also by Plutarch in his life of Pyrrhus.
  Fact 1.0: The author wrote a history of the Diadochi and their descendants.
  Fact 1.1: The history covers the period from the death of Alexander to the war with Pyrrhus (323–272 BC).
  Fact 1.2: The history is one of the chief authorities used by Diodorus Siculus (xviii.–xx.).
  Fact 1.3: The history was also used by Plutarch in his life of Pyrrhus.

Retrieved items:
<item 1>
Napoleon
Unhappy with this change of policy by the Portuguese government, Napoleon sent an army to invade Portugal. On 17 October 1807, 24,000 French troops under
General Junot crossed the Pyrenees with Spanish cooperation and headed towards Portugal to enforce Napoleon's orders. This attack was the first step in what
would eventually become the Peninsular War, a six-year struggle that significantly sapped French strength. Throughout the winter of 1808, French agents became
increasingly involved in Spanish internal affairs, attempting to incite discord between members of the Spanish royal family. On 16 February 1808, secret French
machinations finally materialized when Napoleon announced that he would intervene to mediate between the rival political factions in the country. Marshal Murat
led 120,000 troops into Spain and the French arrived in Madrid on 24 March, where wild riots against the occupation erupted just a few weeks later. Napoleon
appointed his brother, Joseph Bonaparte, as the new King of Spain in the summer of 1808. The appointment enraged a heavily religious and conservative Spanish
population. Resistance to French aggression soon spread throughout the country.
</item 1>

<item 2>
Roman Republic
Caesar was now the primary figure of the Roman state, enforcing and entrenching his powers. His enemies feared that he had ambitions to become an autocratic
ruler. Arguing that the Roman Republic was in danger, a group of senators hatched a conspiracy and assassinated Caesar at a meeting of the Senate in March 44
BC.  Mark Antony, Caesar's lieutenant, condemned Caesar's assassination, and war broke out between the two factions. Antony was denounced as a public enemy, and
Caesar's adopted son and chosen heir, Gaius Octavianus, was entrusted with the command of the war against him. At the Battle of Mutina Mark Antony was defeated
by the consuls Hirtius and Pansa, who were both killed.
</item 2>

<item 3>
Battle of Mojkovac
The Battle of Mojkovac was a World War I battle fought between 6 January and 7 January 1916 near Mojkovac, Montenegro, between the armies of Austria-Hungary and
Montenegro. It ended with a Montenegrin Pyrrhic victory.
</item 3>

<item 4>
Epigoni
In Greek mythology, Epigoni (; from , meaning "offspring") are the sons of the Argive heroes who had fought and been killed in the first Theban war, the subject
of the "Thebaid", in which Polynices and six allies (the Seven Against Thebes) attacked Thebes because Polynices' brother, Eteocles, refused to give up the
throne as promised. The second Theban war, also called the war of the Epigoni, occurred ten years later, when the Epigoni, wishing to avenge the death of their
fathers, attacked Thebes.
</item 4>

<item 5>
Siege of Genoa (1800)
During the Siege of Genoa (6 April – 4 June 1800) the Austrians besieged and captured Genoa. However, this was a pyrrhic victory as the smaller French force at
Genoa under André Masséna had diverted enough Austrian troops to enable Napoleon to win the Battle of Marengo and defeat the Austrians.
</item 5>

<item 6>
Battle of Preveza
The Battle of Preveza was a naval battle that took place on 28 September 1538 near Preveza in northwestern Greece between an Ottoman fleet and that of a
Christian alliance assembled by Pope Paul III in which the Ottoman fleet defeated the allies. It occurred in the same area in the Ionian Sea as the Battle of
Actium, 31 BC. It was one of the three largest sea battles that took place in the sixteenth century Mediterranean.
</item 6>

<item 7>
Roman Republic
The exact date of transition can be a matter of interpretation. Historians have variously proposed Julius Caesar's crossing of the Rubicon River in 49 BC,
Caesar's appointment as dictator for life in 44 BC, and the defeat of Mark Antony and Cleopatra at the Battle of Actium in 31 BC. However, most use the same
date as did the ancient Romans themselves, the Roman Senate's grant of extraordinary powers to Octavian and his adopting the title Augustus in 27 BC, as the
defining event ending the Republic.
</item 7>

<item 8>
Battle of Savenay
The Battle of Savenay took place on 23 December 1793, and marks the end of the Virée de Galerne operational phase of the first war in the Vendée after the
French Revolution. A Republican force of approximately 18,000 decisively defeated the Armée Catholique et Royale force of 6,000 at Savenay.
</item 8>

<item 9>
Hieronymus of Cardia
He wrote a history of the Diadochi and their descendants, encompassing the period from the death of Alexander to the war with Pyrrhus (323–272 BC), which is one
of the chief authorities used by Diodorus Siculus (xviii.–xx.) and also by Plutarch in his life of Pyrrhus.
</item 9>

<item 10>
Hundred Years' War
The Hundred Years' War was a series of conflicts waged from 1337 to 1453 by the House of Plantagenet, rulers of the Kingdom of England, against the House of
Valois, rulers of the Kingdom of France, over the succession to the French throne. Each side drew many allies into the war. It was one of the most notable
conflicts of the Middle Ages, in which five generations of kings from two rival dynasties fought for the throne of the largest kingdom in Western Europe. The
war marked both the height of chivalry and its subsequent decline, and the development of strong national identities in both countries.
</item 10>

<item 11>
Hundred Years' War
Navarre Papal States Commanders and leaders Philip VI (1337 - 1350) John II (1350 - 1364) Charles V (1364 - 1380) Charles VI (1380 - 1422) Charles VII (1422 -
1453) Edward III (1337 - 1377) Richard II (1377 - 1399) Henry IV (1399 - 1413) Henry V (1413 - 1422) Henry VI (1422 - 1453)
</item 11>

<item 12>
Hellenistic period
Antigonus II, a student of Zeno of Citium, spent most of his rule defending Macedon against Epirus and cementing Macedonian power in Greece, first against the
Athenians in the Chremonidean War, and then against the Achaean League of Aratus of Sicyon. Under the Antigonids, Macedonia was often short on funds, the
Pangaeum mines were no longer as productive as under Philip II, the wealth from Alexander's campaigns had been used up and the countryside pillaged by the
Gallic invasion. A large number of the Macedonian population had also been resettled abroad by Alexander or had chosen to emigrate to the new eastern Greek
cities. Up to two thirds of the population emigrated, and the Macedonian army could only count on a levy of 25,000 men, a significantly smaller force than under
Philip II.
</item 12>

<item 13>
Hellenistic period
Between 301 and 219 BCE the Ptolemies ruled Judea in relative peace, and Jews often found themselves working in the Ptolemaic administration and army, which led
to the rise of a Hellenized Jewish elite class (e.g. the Tobiads). The wars of Antiochus III brought the region into the Seleucid empire; Jerusalem fell to his
control in 198 and the Temple was repaired and provided with money and tribute. Antiochus IV Epiphanes sacked Jerusalem and looted the Temple in 169 BCE after
disturbances in Judea during his abortive invasion of Egypt. Antiochus then banned key Jewish religious rites and traditions in Judea. He may have been
attempting to Hellenize the region and unify his empire and the Jewish resistance to this eventually led to an escalation of violence. Whatever the case,
tensions between pro and anti-Seleucid Jewish factions led to the 174–135 BCE Maccabean Revolt of Judas Maccabeus (whose victory is celebrated in the Jewish
festival of Hanukkah).
</item 13>

<item 14>
Julius Caesar's invasions of Britain
In the course of his Gallic Wars, Julius Caesar invaded Britain twice: in 55 and 54 BC. The first invasion, in late summer, was unsuccessful, gaining the Romans
little else besides a beachhead on the coast of Kent. The second invasion achieved more: the Romans installed a king, Mandubracius, who was friendly to Rome,
and they forced the submission of Mandubracius's rival, Cassivellaunus. No territory was conquered and held for Rome; instead, all Roman - occupied territory
was restored to the allied Trinovantes, along with the promised tribute of the other tribes in what is now eastern England.
</item 14>

<item 15>
Pyrrhic victory
"Pyrrhic victory" is named after King Pyrrhus of Epirus, whose army suffered irreplaceable casualties in defeating the Romans at the Battle of Heraclea in 280
BC and the Battle of Asculum in 279 BC, during the Pyrrhic War. After the latter battle, Plutarch relates in a report by Dionysius:
</item 15>

<item 16>
Battle of Lens
The Battle of Lens (20 August 1648) was a French victory under Louis II de Bourbon, Prince de Condé against the Spanish army under Archduke Leopold Wilhelm in
the Thirty Years' War (1618–1648). It was the last major battle of the war and a French victory. The battle cemented the reputation of Condé as one of the
greatest generals of his age.
</item 16>

<item 17>
Roman Republic
The first Roman republican wars were wars of both expansion and defence, aimed at protecting Rome itself from neighbouring cities and nations and establishing
its territory in the region. Initially, Rome's immediate neighbours were either Latin towns and villages, or else tribal Sabines from the Apennine hills beyond.
One by one Rome defeated both the persistent Sabines and the local cities, both those under Etruscan control and those that had cast off their Etruscan rulers.
Rome defeated Latin cities in the Battle of Lake Regillus in 496 BC, the Battle of Mons Algidus in 458 BC, the Battle of Corbione in 446 BC, the Battle of
Aricia, and especially the Battle of the Cremera in 477 BC wherein it fought against the most important Etruscan city of Veii.
</item 17>

<item 18>
Surena
Surena or Suren, also known as Rustaham Suren (died 53 BC) was a Parthian "spahbed" ("general" or "commander") during the 1st century BC. He was the leader of
the House of Suren and was best known for defeating the Romans in the Battle of Carrhae. Under his command Parthians decisively defeated a numerically superior
Roman invasion force under the command of Marcus Licinius Crassus. It is commonly seen as one of the earliest and most important battles between the Roman and
Parthian empires and one of the most crushing defeats in Roman history.
</item 18>

<item 19>
Hundred Years' War
Hundred Years' War Clockwise, from top left: The Battle of La Rochelle, The Battle of Agincourt, The Battle of Patay, Joan of Arc at the Siege of Orléans Date
24 May 1337 -- 19 October 1453 Location France, the Low Countries, Great Britain, Iberian peninsula Result French victory House of Valois retains the French
throne English claims to the French throne de facto abandoned Strengthening of the French monarchy Rise of nationalistic identities in England and France
Decline of chivalry Decline of feudalism Territorial changes France acquired the English continental possessions England retained ownership of the Channel
Islands and Calais Belligerents Kingdom of France County of Flanders Duchy of Burgundy Duchy of Brittany Kingdom of Scotland Kingdom of Bohemia Duchy of
Lorraine Republic of Genoa Crown of Castile Crown of Aragon Kingdom of Majorca Avignon Papacy Kingdom of England Principality of Wales Duchy of Aquitaine
English Kingdom of France Duchy of Brittany Duchy of Burgundy County of Flanders County of Hainaut Kingdom of Portugal Kingdom of Navarre Papal States
Commanders and leaders Philip VI (1337 - 1350)
</item 19>

<item 20>
Tiberius Coruncanius
Tiberius Coruncanius (died 241 BC) was a consul of the Roman Republic in 280 BC. As a military commander in that year and the following, he was known for the
battles against Pyrrhus of Epirus that led to the expression "Pyrrhic victory". He was the first plebeian Pontifex Maximus, and possibly the first teacher of
Roman law to offer public instruction.
</item 20>
=== END ITEM id=9ed846ff2b99e2bb ===

=== ITEM id=7cc2ca337b72944a ===
Gold sentences and facts:
Sentence 0: The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire). Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a ``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but this plan was ended by the Battle of Chinsurah. After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also abolished.
  Fact 0.0: The break-up of the centralised Mughal empire by 1750 led to the creation of numerous semi-independent kingdoms.
  Fact 0.1: The semi-independent kingdoms were all provinces of the former Mughal empire.
  Fact 0.2: Nawab Siraj ud-Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757.
  Fact 0.3: After Plassey, the Nawab of Bengal became a puppet ruler depending on military support from the British East India Company to secure their throne.
  Fact 0.4: Siraj-ud-Daulah was replaced by Mir Jaffer.
  Fact 0.5: Robert Clive personally led Mir Jaffer to the throne.
  Fact 0.6: Mir Jaffer's throne was secured after the British triumph in the battle.
  Fact 0.7: Mir Jaffer briefly tried to re-assert his power by allying with the Dutch.
  Fact 0.8: The Dutch alliance plan of Mir Jaffer was ended by the Battle of Chinsurah.
  Fact 0.9: After the defeat at the Battle of Buxar, the Mughal Emperor Shah Alam II granted the Diwani (revenue collection) of Bengal to the British East India Company in August 1765.
  Fact 0.10: The East India Company appointed Warren Hastings as its first Governor General of Bengal in 1773.
  Fact 0.11: After these events, the authority of the Nawabs became restricted.
  Fact 0.12: By 1773, the British East India Company asserted much authority.
  Fact 0.13: By 1773, the British East India Company formed the Bengal Presidency over areas ruled by the Nawabs, i.e. the Bengal subah, along with some other regions.
  Fact 0.14: By 1773, the British East India Company abolished the system of Dual Government.
  Fact 0.15: In 1793, during Nawab Mubarak ud-Daulah's reign, the Nizamat (military power, civil and criminal justice) was abolished.
  Fact 0.16: In 1793 the British East India Company annexed this former Mughal province as part of its empire.
  Fact 0.17: In 1793 the British East India Company took complete control of the region.
  Fact 0.18: After 1793, the Nawabs of Bengal became mere pensioners of the British East India Company.
  Fact 0.19: All the Diwan offices except the Diwan Ton were also abolished.
Sentence 1: After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
  Fact 1.0: After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved.
  Fact 1.1: After the Indian Rebellion of 1857, Britain's possessions and protectorates on the Indian subcontinent were formally incorporated into the British Empire.
  Fact 1.2: The Queen had a relatively balanced view of the conflict.
  Fact 1.3: The Queen condemned atrocities on both sides.
  Fact 1.4: The Queen wrote of her feelings of horror and regret at the result of this bloody civil war.
  Fact 1.5: The Queen, urged on by Albert, insisted that an official proclamation announcing the transfer of power from the company to the state should breathe feelings of generosity, benevolence and religious toleration.
  Fact 1.6: At the Queen's behest, a reference threatening the undermining of native religions and customs was replaced.
  Fact 1.7: The replacement passage guaranteed religious freedom.

Retrieved items:
<item 1>
History of India
After this victory, Nader captured and sacked Delhi, carrying away many treasures, including the Peacock Throne. The Mughal dynasty was reduced to puppet rulers
by 1757. The remnants of the Mughal dynasty were finally defeated during the Indian Rebellion of 1857, also called the 1857 War of Independence, and the remains
of the empire were formally taken over by the British while the Government of India Act 1858 let the British Crown assume direct control of India in the form of
the new British Raj.
</item 1>

<item 2>
Partition of Bengal (1905)
Due to these political protests, the two parts of Bengal were reunited on 12 December 1911. A new partition which divided the province on linguistic, rather
than religious grounds followed, with the Hindi, Oriya and Assamese areas separated to form separate administrative units: Bihar and Orissa Province was created
to the west, and Assam Province to the east. The administrative capital of British India was moved from Calcutta to New Delhi as well.
</item 2>

<item 3>
Jyoti Basu
Basu was elected to the Bengal Legislative Assembly in 1946, contesting the Railway constituency. He served as the Leader of Opposition for a long time when Dr.
Bidhan Chandra Roy was the Chief Minister of West Bengal. Jyoti Basu led a number of agitations against the State Government and earned enviable popularity as a
politician particularly among the students and youth. Beside organising the movements of the Railway Labourers, he led a movement by the teachers demanding a
hike in salary. When the Communist Party of India split in 1964, Basu became one of the first nine members of the Politburo of the newly formed Communist Party
of India (Marxist). In 1967 and 1969, Basu became Deputy Chief Minister of West Bengal in the United Front governments. In 1967, after the defeat of the
Congress Government, Jyoti Basu was sworn-in as the Deputy Chief Minister under the Chief Ministership of Ajoy Mukherjee. In 1970, he narrowly escaped an
assassination attempt at the Patna railway station.
</item 3>

<item 4>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 4>

<item 5>
History of India
During this period, Bengal witnessed an intellectual awakening that is in some way similar to the Renaissance in Europe during the 16th century, although
Europeans of that age were not confronted with the challenge and influence of alien colonialism. This movement questioned existing orthodoxies, particularly
with respect to women, marriage, the dowry system, the caste system, and religion. One of the earliest social movements that emerged during this time was the
Young Bengal movement, which espoused rationalism and atheism as the common denominators of civil conduct among upper caste educated Hindus. It played an
important role in reawakening Indian minds and intellect across the sub-continent.
</item 5>

<item 6>
Hicky's Bengal Gazette
Hicky's Bengal Gazette or the Original Calcutta General Advertiser was an English language weekly newspaper published in Kolkata (then Calcutta), the capital of
British India. It was the first newspaper printed in Asia, and was published for two years, before the East India Company seized the newspaper's types and
printing press. Founded by James Augustus Hicky, a highly eccentric Irishman who had previously spent two years in jail for debt, the newspaper was a strong
critic of the administration of the Governor General Warren Hastings. The newspaper was important for its provocative journalism well before its time and its
fight for free expression in India.
</item 6>

<item 7>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 7>

<item 8>
New Delhi
Calcutta (now Kolkata) was the capital of India during the British Raj until December 1911. Calcutta had become the epicenter of the nationalist movements since
the late nineteenth century led to the Partition of Bengal by then Viceroy of British India Lord Curzon. This created massive political and religious upsurge
including political assassinations of British officials in Calcutta. The anti-colonial sentiments amongst public leading to complete boycott of British goods
forced the colonial government to reunite the Bengal partition and immediate shift of the capital to New Delhi.
</item 8>

<item 9>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 9>

<item 10>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 10>

<item 11>
Partition of India
Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete
assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue
orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures
to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the
partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was
reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the
partition, to which Gandhi wrote the reply: "Have I ever opposed you?
</item 11>

<item 12>
History of Kolkata
Kolkata, formerly known as Calcutta in English, is the capital of the Indian state of West Bengal and is located in eastern India on the east bank of the River
Hooghly. The city was a colonial city developed by the British East India Company and then by the British Empire. Kolkata was the capital of the British Indian
empire until 1911 when the capital was relocated to Delhi. Kolkata grew rapidly in the 19th century to become the second city of the British Empire. This was
accompanied by the development of a culture that fused European philosophies with Indian tradition.
</item 12>

<item 13>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 13>

<item 14>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 14>

<item 15>
West Pakistan
The office of Governor of West Pakistan was a largely ceremonial position but later Governors wielded some executive powers as well. The first Governor was
Mushtaq Ahmed Gurmani, who was also the last Governor of West Punjab. Ayub Khan abolished the Governor's office and instead established the Martial Law
Administrator of West Pakistan (MLA West).
</item 15>

<item 16>
List of governors-general of India
After the Indian Rebellion of 1857, the company rule was brought to an end, and the British India along with princely states came under the direct rule of the
Crown. The Government of India Act 1858 created the office of Secretary of State for India in 1858 to oversee the affairs of India, which was advised by a new
Council of India with 15 members (based in London). The existing Council of Four was formally renamed as the Council of Governor General of India or Executive
Council of India. The Council of India was later abolished by Government of India Act 1935.
</item 16>

<item 17>
Ministry of Public Enterprises (West Bengal)
The Ministry of Public Enterprises of West Bengal is a Bengal government ministry. It is a ministry which mainly exercises administrative control over a large
number of undertakings in the State sector, so that a co-ordinated policy for their betterment could be implemented. At present 24 Enterprises are under the
administrative control of this department.
</item 17>

<item 18>
British Empire
The pro-decolonisation Labour government, elected at the 1945 general election and led by Clement Attlee, moved quickly to tackle the most pressing issue facing
the empire: that of Indian independence. India's two major political parties—the Indian National Congress and the Muslim League—had been campaigning for
independence for decades, but disagreed as to how it should be implemented. Congress favoured a unified secular Indian state, whereas the League, fearing
domination by the Hindu majority, desired a separate Islamic state for Muslim-majority regions. Increasing civil unrest and the mutiny of the Royal Indian Navy
during 1946 led Attlee to promise independence no later than 1948. When the urgency of the situation and risk of civil war became apparent, the newly appointed
(and last) Viceroy, Lord Mountbatten, hastily brought forward the date to 15 August 1947. The borders drawn by the British to broadly partition India into Hindu
and Muslim areas left tens of millions as minorities in the newly independent states of India and Pakistan. Millions of Muslims subsequently crossed from India
to Pakistan and Hindus vice versa, and violence between the two communities cost hundreds of thousands of lives.
</item 18>

<item 19>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 19>

<item 20>
Jyoti Basu
In 1970, he narrowly escaped an assassination attempt at the Patna railway station. Though CPI(M) became the single largest party in the assembly elections in
1971, the party was refused the chance to form a ministry and presidents' Rule was imposed in West Bengal.
</item 20>
=== END ITEM id=7cc2ca337b72944a ===

=== ITEM id=01a532b045847d71 ===
Gold sentences and facts:
Sentence 0: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 0.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 0.1: Anhalt-Bitterfeld is a neighboring district of Wittenberg.
  Fact 0.2: Dessau-Roßlau is a neighboring district-free city of Wittenberg.
  Fact 0.3: Potsdam-Mittelmark is a neighboring district of Wittenberg.
  Fact 0.4: Teltow-Fläming is a neighboring district of Wittenberg.
  Fact 0.5: Elbe-Elster is a neighboring district of Wittenberg.
  Fact 0.6: Potsdam-Mittelmark, Teltow-Fläming, and Elbe-Elster are in Brandenburg.
  Fact 0.7: Nordsachsen is a neighboring district of Wittenberg.
  Fact 0.8: Nordsachsen is in the Free State of Saxony.
Sentence 1: Nuestra Señora de la Porteria Parish Church (also "Our Lady of the Gate Parish Church"), commonly known as Daraga Church, is a Roman Catholic Church in the municipality of Daraga, Albay, Philippines under the jurisdiction of the Roman Catholic Diocese of Legazpi. The church was built by the Franciscans in 1772 under the patronage of the Our Lady of the Gate. Certain church sections were declared as a National Cultural Treasure of the Philippines in 2007.
  Fact 1.0: Nuestra Señora de la Porteria Parish Church is also known as "Our Lady of the Gate Parish Church".
  Fact 1.1: Nuestra Señora de la Porteria Parish Church is commonly known as Daraga Church.
  Fact 1.2: Nuestra Señora de la Porteria Parish Church is a Roman Catholic Church.
  Fact 1.3: Nuestra Señora de la Porteria Parish Church is in the municipality of Daraga, Albay, Philippines.
  Fact 1.4: Nuestra Señora de la Porteria Parish Church is under the jurisdiction of the Roman Catholic Diocese of Legazpi.
  Fact 1.5: Nuestra Señora de la Porteria Parish Church was built by the Franciscans.
  Fact 1.6: Nuestra Señora de la Porteria Parish Church was built in 1772.
  Fact 1.7: Nuestra Señora de la Porteria Parish Church was built under the patronage of Our Lady of the Gate.
  Fact 1.8: Certain sections of Nuestra Señora de la Porteria Parish Church were declared a National Cultural Treasure of the Philippines.
  Fact 1.9: Certain sections of Nuestra Señora de la Porteria Parish Church were declared a National Cultural Treasure of the Philippines in 2007.
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther.
  Fact 2.1: Jan Hus attempted to reform the Catholic Church before Luther.
  Fact 2.2: Peter Waldo attempted to reform the Catholic Church before Luther.
  Fact 2.3: John Wycliffe attempted to reform the Catholic Church before Luther.
  Fact 2.4: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.5: Luther began by criticising the sale of indulgences.
  Fact 2.6: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.7: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.8: The Protestant Reformation incorporated doctrinal changes, including a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.9: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.10: The core motivation behind the doctrinal changes of the Reformation was theological.
  Fact 2.11: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 2.12: Another factor in the Reformation was the Western Schism, which eroded loyalty to the Papacy.
  Fact 2.13: Another factor in the Reformation was the perceived corruption of the Roman Curia.
  Fact 2.14: Another factor in the Reformation was the impact of humanism.
  Fact 2.15: Another factor in the Reformation was the new learning of the Renaissance, which questioned much traditional thought.
Sentence 3: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 3.0: Martin Luther harshly polemicized against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 3.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 3.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 3.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 3.4: Luther was a firm adherent of the Immaculate Conception some three hundred years before its dogmatization.
  Fact 3.5: The Immaculate Conception was dogmatized by Pope Pius IX in 1854.
  Fact 3.6: Others maintain that Luther changed his position on the Immaculate Conception in later years.
  Fact 3.7: At that time, the Immaculate Conception was undefined in the Church.
  Fact 3.8: Luther maintained the sinlessness of Mary throughout her life.
  Fact 3.9: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 3.10: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 3.11: Luther later stopped celebrating the feast of the Assumption of Mary.
  Fact 3.12: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 3.13: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary.
  Fact 3.14: Luther's preaching and argument about the veneration of Mary ranged from childlike piety to sophisticated polemics.
  Fact 3.15: Luther's views on Mary are intimately linked to his Christocentric theology.
  Fact 3.16: Luther's views on Mary are linked to the consequences of his Christocentric theology for liturgy and piety.
  Fact 3.17: Luther, while revering Mary, came to criticize the "Papists" for blurring the line between high admiration of the grace of God wherever it is seen in a human being and religious service given to another creature.
  Fact 3.18: Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 3.19: Luther considered the Roman Catholic practice of making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 3.20: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 3.21: The sermon was preached at Wittenberg.
  Fact 3.22: The sermon was preached only a month before Luther's death.

Retrieved items:
<item 1>
Daraga Church
Nuestra Señora de la Porteria Parish Church (also "Our Lady of the Gate Parish Church"), commonly known as Daraga Church, is a Roman Catholic Church in the
municipality of Daraga, Albay, Philippines under the jurisdiction of the Roman Catholic Diocese of Legazpi. The church was built by the Franciscans in 1772
under the patronage of the Our Lady of the Gate. Certain church sections were declared as a National Cultural Treasure of the Philippines in 2007.
</item 1>

<item 2>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 2>

<item 3>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 3>

<item 4>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 4>

<item 5>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 5>

<item 6>
States of Germany
The debate on a new delimitation of the German territory started in 1919 as part of discussions about the new constitution. Hugo Preuss, the father of the
Weimar Constitution, drafted a plan to divide the German Reich into 14 roughly equal-sized states. His proposal was turned down due to opposition of the states
and concerns of the government. Article 18 of the constitution enabled a new delimitation of the German territory but set high hurdles: Three fifth of the votes
handed in, and at least the majority of the population are necessary to decide on the alteration of territory. In fact, until 1933 there were only four changes
in the configuration of the German states: The 7 Thuringian states were merged in 1920, whereby Coburg opted for Bavaria, Pyrmont joined Prussia in 1922, and
Waldeck did so in 1929. Any later plans to break up the dominating Prussia into smaller states failed because political circumstances were not favorable to
state reforms.
</item 6>

<item 7>
Germany
Most of the Muslims are Sunnis and Alevites from Turkey, but there are a small number of Shi'ites, Ahmadiyyas and other denominations.Other religions comprising
less than one per cent of Germany's population are Buddhism with 270,000 adherents, Judaism with 200,000 adherents, and Hinduism with some 100,000 adherents.
All other religious communities in Germany have fewer than 50,000 adherents each.
</item 7>

<item 8>
Erfurt Cathedral
Erfurt Cathedral (, officially "Hohe Domkirche St. Marien zu Erfurt", English: Cathedral Church of St Mary at Erfurt), also known as St Mary's Cathedral, is the
largest and oldest church building in the Thuringian city of Erfurt, central Germany. It is the episcopal seat of the Roman Catholic Diocese of Erfurt. The
cathedral was mainly built in the International Gothic style and is located on a hillside overlooking the main town square (, Cathedral Square). Former German
names include and .
</item 8>

<item 9>
Germany
In 2011, 33% of Germans were not members of officially recognised religious associations with special status. Irreligion in Germany is strongest in the former
East Germany, which used to be predominantly Protestant before state atheism, and major metropolitan areas.A 2017 estimate even shows that 37.0% of the German
population were nonconfessional.Islam is the second largest religion in the country. In the 2011 census, 1.9% of the census population (1.52 million people)
gave their religion as Islam, but this figure is deemed unreliable because a disproportionate number of adherents of this religion (and other religions, such as
Judaism) are likely to have made use of their right not to answer the question. Figures from Religionswissenschaftlicher Medien- und Informationsdienst suggest
a figure of 4.4 to 4.7 million (around 5.5% of the population) in 2015. A study conducted by the Federal Office for Migration and Refugees found that between
2011 and 2015 the Muslim population rose by 1.2 million people, mostly due to immigration.
</item 9>

<item 10>
Protestantism
During the Reformation, the term was hardly used outside of the German politics. The word evangelical (German: evangelisch), which refers to the gospel, was
much more widely used for those involved in the religious movement. Nowadays, this word is still preferred among some of the historical Protestant
denominations, above all the ones in the German-speaking area such as the EKD. The German word evangelisch means Protestant, and is different from the German
evangelikal, which refers to churches shaped by Evangelicalism. The English word evangelical usually refers to Evangelical Protestant churches, and therefore
not to Protestantism as a whole. It traces its roots back to the Puritans in England, where Evangelicalism originated, and then was brought to the United
States. The word reformatorisch is used as an alternative for evangelisch in German, and is different from English reformed (German: reformiert), which refers
to churches shaped by ideas of John Calvin, Huldrych Zwingli and other Reformed theologians.
</item 10>
=== END ITEM id=01a532b045847d71 ===

=== ITEM id=045162bc0a5dc0a7 ===
Gold sentences and facts:
Sentence 0: Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson. When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
  Fact 0.0: Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell.
  Fact 0.1: Ain't Living Long Like This was released in 1978 by Warner Bros. Records.
  Fact 0.2: Ain't Living Long Like This failed to enter the Top Country Albums chart.
  Fact 0.3: The songs 'Elvira', 'Baby Better Start Turnin' 'Em Down', and '(Now and Then, There's) A Fool Such as I' were released as singles.
  Fact 0.4: The singles 'Elvira', 'Baby Better Start Turnin' 'Em Down', and '(Now and Then, There's) A Fool Such as I' all failed to chart within the top 40.
  Fact 0.5: Ain't Living Long Like This is considered one of Crowell's best and most influential albums.
  Fact 0.6: Brett Hartenbach of Allmusic said the album "not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one of his own or the work of another writer".
  Fact 0.7: Most of the songs on Ain't Living Long Like This were later covered by other artists, including The Oak Ridge Boys and Alan Jackson.
  Fact 0.8: When the album was re-released in 2002, the font on the cover was enlarged to make it more legible.
Sentence 1: The Houston Kid is the 10th album by American country music singer Rodney Crowell. It was released through Sugar Hill in 2001. The album includes the single "I Walk the Line Revisited", recorded in collaboration with Johnny Cash, which peaked at number 61 on the Hot Country Songs charts in late 1998.
  Fact 1.0: The Houston Kid is the 10th album by American country music singer Rodney Crowell.
  Fact 1.1: The Houston Kid was released through Sugar Hill in 2001.
  Fact 1.2: The Houston Kid includes the single 'I Walk the Line Revisited'.
  Fact 1.3: 'I Walk the Line Revisited' was recorded in collaboration with Johnny Cash.
  Fact 1.4: 'I Walk the Line Revisited' peaked at number 61 on the Hot Country Songs charts in late 1998.
Sentence 2: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 2.0: Warner Bros. Records has the parent company Warner Music Group.
  Fact 2.1: Warner Bros. Records was founded on March 19, 1958.
  Fact 2.2: Warner Bros. Records was founded 60 years ago.
  Fact 2.3: Warner Bros. Records was founded by James Conkling.
  Fact 2.4: Warner Bros. Records is self-distributed in the US.
  Fact 2.5: Warner Bros. Records is distributed outside the US by WEA International.
  Fact 2.6: Rhino Entertainment Company handles the re-issues of Warner Bros. Records.
  Fact 2.7: The genre of Warner Bros. Records is listed as Various.
  Fact 2.8: Warner Bros. Records has country of origin United States.
  Fact 2.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 2.10: Warner Bros. Records has the official website warnerbrosrecords.com.

Retrieved items:
<item 1>
Breakwater Cat
Breakwater Cat is the tenth album by American singer Thelma Houston, released in 1980 on RCA Records. The 12" single "Suspicious Minds" became a popular club
hit. "Breakwater Cat" contains five songs written by Jimmy Webb, who was also the executive producer of the album.
</item 1>

<item 2>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 2>

<item 3>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 3>

<item 4>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 4>

<item 5>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 5>

<item 6>
The Houston Kid
The Houston Kid is the 10th album by American country music singer Rodney Crowell. It was released through Sugar Hill in 2001. The album includes the single "I
Walk the Line Revisited", recorded in collaboration with Johnny Cash, which peaked at number 61 on the Hot Country Songs charts in late 1998.
</item 6>

<item 7>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 7>

<item 8>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 8>

<item 9>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 9>

<item 10>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 10>
=== END ITEM id=045162bc0a5dc0a7 ===
