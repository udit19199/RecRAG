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

=== ITEM id=b082d66aade14566 ===
Gold sentences and facts:
Sentence 0: Ford was involved in the Boy Scouts of America , and earned that program 's highest rank , Eagle Scout . He is the only Eagle Scout to have ascended to the U.S. Presidency .
  Fact 0.0: Ford was involved in the Boy Scouts of America.
  Fact 0.1: Ford earned the Boy Scouts of America program's highest rank, Eagle Scout.
  Fact 0.2: Ford is the only Eagle Scout to have ascended to the U.S. Presidency.

Retrieved items:
<item 1>
President of the United States
Harry S. Truman , president when this term limit came into force , was exempted from its limitations , and briefly sought a second full term -- to which he
would have otherwise inelegible for election to , as he had been president for more than two years of Roosevelt 's fourth term -- before he withdrew from the
1952 election . Since the amendment 's adoption , five presidents have served two full terms : Dwight D. Eisenhower , Ronald Reagan , Bill Clinton , George W.
Bush , and Barack Obama . Both Jimmy Carter and George H.W. Bush sought a second term , but were defeated . Richard Nixon was elected to a second term , but
resigned before completing it . Lyndon B. Johnson , having held the presidency for one full term in addition to only 14 months of John F. Kennedy 's unexpired
term , was eligible for a second full term in 1968 , but withdrew from Democratic Primary . Additionally , Gerald Ford , who served out the last two years and
five months of Nixon 's second term , sought a full term , but was defeated by Jimmy Carter in the 1976 election .
</item 1>

<item 2>
President of the United States
Boy Scouts of America . Retrieved November 9 , 2017 . Jump up ^ Grier , Peter ( April 25 , 2011 ) . `` The ( not so ) secret history of the White House Easter
Egg Roll '' . The Christian Science Monitor . Archived from the original on July 30 , 2012 . Retrieved July 30 , 2012 . Jump up ^ Hesse , Monica ( November 21 ,
2007 ) . `` Turkey Pardons , The Stuffing of Historic Legend '' . The Washington Post . Retrieved May 14 , 2011 . Jump up ^ Gibbs , Nancy ( November 13 , 2008 )
. `` How Presidents Pass The Torch '' . Time . Retrieved May 6 , 2011 . Jump up ^ Dorning , Mike ( January 22 , 2009 ) . `` A note from Bush starts morning in
the Oval Office '' . Chicago Tribune . Archived from the original on December 28 , 2011 . Retrieved May 6 , 2011 .
</item 2>

<item 3>
Gerald Ford
Ford was the only person to hold the presidential office without being elected as either president or vice-president . The choice of Ford to fulfill Spiro Agnew
's vacated role as vice president was based on Ford 's reputation for openness and honesty . `` In all the years I sat in the House , I never knew Mr. Ford to
make a dishonest statement nor a statement part - true and part - false . He never attempted to shade a statement , and I never heard him utter an unkind word ,
'' said Martha Griffiths . The trust the American people had in him was rapidly and severely tarnished by his pardon of Nixon . Nonetheless , many grant in
hindsight that he had respectably discharged with considerable dignity a great responsibility that he had not sought . His subsequent loss to Carter in 1976 has
come to be seen as an honorable sacrifice he made for the nation . In spite of his athletic record and remarkable career accomplishments , Ford acquired a
reputation as a clumsy , likable , and simple - minded Everyman .
</item 3>

<item 4>
The president has ceremonial duties, including maintaining traditions begun by predecessors. William Howard Taft started the presidential first-pitch tradition
in 1910; nearly every president since has thrown a ceremonial pitch, and presidents have served as honorary presidents of the Boy Scouts of America. Rutherford
B. Hayes began the White House Easter egg roll in 1878. The text also notes that “POTUS” originated as telegraph shorthand in 1879 and lists nine vice
presidents who completed a predecessor’s term
</item 4>

<item 5>
Gerald Ford
Ford was made a 33 ° Scottish Rite Mason on September 26 , 1962 . In April 1975 , Ford was elected by a unanimous vote Honorary Grand Master of the
International Supreme Council , Order of DeMolay , a position in which he served until January 1977 . Ford received the degrees of York Rite Masonry ( Chapter
and Council degrees ) in a special ceremony in the Oval Office on January 11 , 1977 , during his term as President of the United States . Honors ( edit ) Ford
honored on U.S Postage , issue of 2007 Ford received the Distinguished Eagle Scout Award in May 1970 , as well as the Silver Buffalo Award , from the Boy Scouts
of America . In 1974 , he also received the highest distinction of the Scout Association of Japan , the Golden Pheasant Award . In 1985 , he received the 1985
Old Tom Morris Award from the Golf Course Superintendents Association of America , GCSAA 's highest honor . In 1992 , the U.S. Navy Memorial Foundation awarded
Ford its Lone Sailor Award for his naval service and his subsequent government service .
</item 5>

<item 6>
President of the United States
For example , Franklin Delano Roosevelt convened a special session of Congress immediately after the December 7 , 1941 , Japanese sneak attack on Pearl Harbor
and asked for a declaration of war . Ceremonial roles President Woodrow Wilson throws out the ceremonial first ball on Opening Day , 1916 As head of state , the
president can fulfill traditions established by previous presidents . William Howard Taft started the tradition of throwing out the ceremonial first pitch in
1910 at Griffith Stadium , Washington , D.C. , on the Washington Senators ' Opening Day . Every president since Taft , except for Jimmy Carter , threw out at
least one ceremonial first ball or pitch for Opening Day , the All - Star Game , or the World Series , usually with much fanfare . The President of the United
States has served as the honorary president of the Boy Scouts of America since the founding of the organization . Other presidential traditions are associated
with American holidays . Rutherford B. Hayes began in 1878 the first White House egg rolling for local children .
</item 6>

<item 7>
Gerald Ford
Legacy of Honor : The Values and Influence of America 's Eagle Scouts . New York : St. Martin 's Press . pp. 12 -- 13 and 87 . ISBN 0 - 312 - 36653 - 1 .
Retrieved December 29 , 2006 . Jump up ^ `` Investigatory Records on Gerald Ford , Applicant for a Commission '' ( PDF ) . Gerald R. Ford Presidential Library .
December 30 , 1941 . Retrieved November 18 , 2010 . Jump up ^ Wertheimer , Linda ( December 27 , 2006 ) . `` Special Report : Former President Gerald Ford Dies
; Sought to Heal Nation Disillusioned by Watergate Scandal '' . National Public Radio . Retrieved April 26 , 2009 . Jump up ^ Perry , Will ( 1974 ) . `` No
Cheers From the Alumni '' . The Wolverines : A Story of Michigan Football ( PDF ) . Huntsville , Alabama : The Strode Publishers . pp. 150 -- 152 . ISBN 0 -
87397 - 055 - 1 .
</item 7>

<item 8>
Gerald Ford
An incident in 1975 , when he tripped while exiting Air Force One in Austria , was famously and repeatedly parodied by Chevy Chase , cementing Ford 's image as
a klutz . Pieces of Ford 's common Everyman image have also been attributed to Ford 's inevitable comparison to Nixon , as well as his perceived Midwestern
stodginess and self - deprecation . Civic and fraternal organizations ( edit ) Ford was a member of several civic organizations , including the Junior Chamber
of Commerce ( Jaycees ) , American Legion , AMVETS , Benevolent and Protective Order of Elks , Sons of the Revolution , and Veterans of Foreign Wars .
Freemasonry ( edit ) Ford was initiated into Freemasonry on September 30 , 1949 . He later said in 1975 , `` When I took my obligation as a master mason --
incidentally , with my three younger brothers -- I recalled the value my own father attached to that order . But I had no idea that I would ever be added to the
company of the Father of our Country and 12 other members of the order who also served as Presidents of the United States . ''
</item 8>

<item 9>
President of the United States
Educational site on the American presidency `` Presidents ' Occupations '' . Retrieved August 20 , 2007 . Listing of every president 's occupations before and
after becoming the commander in chief `` The Masonic Presidents Tour '' . The Masonic Library and Museum of Pennsylvania . Archived from the original on October
12 , 2014 . Retrieved October 7 , 2005 . Brief histories of the Masonic careers of presidents who were members of the Freemasons `` The Presidents '' . American
Experience . Retrieved March 4 , 2007 . PBS site on the American presidency Presidents of the United States : Resource Guides from the Library of Congress
Shapell Manuscript Foundation . Images of documents written by U.S.
</item 9>

<item 10>
Gerald Ford
Bush , Peter Dominick , Robert Griffin , Thomas Kuchel , Mel Laird , Bob Mathias , George Murphy , Dick Poff , Chuck Percy , Al Quie , Charlotte Reid , Hugh
Scott , Bill Steiger , John Tower ( 1968 ) Vacant Title next held by Donald Fraser , Scoop Jackson , Mike Mansfield , John McCormack , Patsy Mink , Ed Muskie ,
Bill Proxmire Preceded by Richard Nixon Republican nominee for President of the United States 1976 Succeeded by Ronald Reagan Political offices Preceded by
Spiro Agnew Vice President of the United States 1973 -- 1974 Succeeded by Nelson Rockefeller Preceded by Richard Nixon President of the United States 1974 --
1977 Succeeded by Jimmy Carter Diplomatic posts Preceded by Valéry Giscard d'Estaing Chair of the Group of Seven 1976 Succeeded by James Callaghan Honorary
titles Preceded by Ronald Reagan Oldest living President of the United States 2004 -- 2006 Succeeded by George H.W.
</item 10>

<item 11>
The references cover U.S. presidents’ ceremonial and transition traditions: the White House Easter Egg Roll (Peter Grier, 2011), turkey pardons (Monica Hesse,
2007), presidential transitions (Nancy Gibbs, 2008), and a note George W. Bush left for Barack Obama in the Oval Office (Mike Dorning, 2009). They also cite a
source on presidents and the Boy Scouts of America.
</item 11>

<item 12>
Gerald Ford served eight months as vice president after Spiro Agnew resigned, then became president without being elected to either executive office—the only
person to do so. A Michigan representative for 25 years, including nine as House minority leader, he signed the Helsinki Accords, oversaw the effective end of
U.S. involvement in Vietnam, and faced severe inflation and recession. His pardon of Richard Nixon for Watergate was highly controversial.
</item 12>

<item 13>
President of the United States
Selection process George Washington , the first president of the United States Eligibility Article II , Section 1 , Clause 5 of the Constitution sets the
following qualifications for holding the presidency : be a natural - born citizen of the United States ; be at least thirty - five years old ; be a resident in
the United States for at least fourteen years . A person who meets the above qualifications is still disqualified from holding the office of president under any
of the following conditions : Under the Twenty - second Amendment , no person can be elected president more than twice . The amendment also specifies that if
any eligible person serves as president or acting president for more than two years of a term for which some other eligible person was elected president , the
former can only be elected president once . Scholars disagree over whether a person precluded by the Twenty - second Amendment to being elected president is
also precluded from being vice president . Under Article I , Section 3 , Clause 7 , upon conviction in impeachment cases , the Senate has the option of
disqualifying convicted individuals from holding federal office , including that of president .
</item 13>

<item 14>
Gerald Ford’s biological father briefly reconnected with him while Ford worked in a Grand Rapids restaurant; they stayed sporadically in touch until his
father’s death in 1941. Ford praised his stepfather and mother for providing a superb upbringing. An Eagle Scout—the only one to become U.S. president—Ford was
a star athlete and football captain at Grand Rapids South High, made the city’s All-City team in 1930, and later played center at the University of Michigan.
</item 14>

<item 15>
President of the United States
Jump up ^ `` Obama signs protection bill for former presidents '' . The Washington Times . January 10 , 2013 . Retrieved August 14 , 2013 . Jump up ^ `` Shock
and Anger Flash Throughout the United States '' . Associated Press . March 31 , 1981 . Retrieved March 11 , 2011 . Jump up ^ `` Four Presidents '' . Reagan
Presidential Library , National Archives and Records Administration . Retrieved April 3 , 2011 . Jump up ^ `` Biography of Richard M. Nixon '' .
obamawhitehouse.archives.gov . , The White House . Jump up ^ 44 U.S.C. § 2112 Further reading Balogh , Brian and Bruce J. Schulman , eds . Recapturing the Oval
Office : New Historical Approaches to the American Presidency ( Cornell University Press , 2015 ) , 311 pp . Bumiller , Elisabeth ( January 2009 ) . `` Inside
the Presidency '' . National Geographic . 215 ( 1 ) : 130 -- 149 . Couch , Ernie .
</item 15>

<item 16>
Gerald Ford
: Zable 1988 : Not presented 1989 : Ebert 1990 : Reagan 1991 : Gibson 1992 : Kemp 1993 : Alexander 1994 : Johnson 1995 : Mathias 1996 : Wooden 1997 : Payne 1998
: Dole 1999 : Richardson 2000 : Staubach 2001 : Cohen 2002 : Shriver 2003 : de Varona 2004 : Page 2005 : Ride 2006 : Kraft 2007 : Tagliabue 2008 : Glenn 2009 :
Albright 2010 : Mitchell 2011 : Dunwoody 2012 : Allen 2013 : Dungy 2014 : Mills 2015 : Jackson 2016 : Ueberroth 2017 : Brooke - Marciniak National Football
Foundation Gold Medal winners 1958 : Dwight D. Eisenhower 1959 : Douglas MacArthur 1960 : Herbert Hoover & Amos Alonzo Stagg 1961 : John F. Kennedy 1962 : Byron
`` Whizzer '' White 1963 : Roger Q. Blough 1964 : Donold B.
</item 16>

<item 17>
Gerald Ford served as U.S. vice president (1973–74) and president (1974–77), succeeding Spiro Agnew and Richard Nixon; Nelson Rockefeller and Jimmy Carter
succeeded him. The 1976 Republican nominee, he lost the presidency to Ronald Reagan in the party’s later nomination contest. Ford chaired the Group of Seven in
1976 and was the oldest living U.S. president from 2004 to 2006. Third-party presidential candidates included Thomas Anderson, Lester
</item 17>

<item 18>
Gerald Ford
That year his biological father , whom Ford described as a `` carefree , well - to - do man who did n't really give a damn about the hopes and dreams of his
firstborn son '' , approached Ford while he was waiting tables in a Grand Rapids restaurant . The two `` maintained a sporadic contact '' until Leslie King ,
Sr. 's death in 1941 . Ford said , `` My stepfather was a magnificent person and my mother equally wonderful . So I could n't have written a better prescription
for a superb family upbringing . '' Eagle Scout Gerald Ford ( circled in red ) in 1929 ; Michigan Governor Fred W. Green at far left , holding hat Ford as a
center on the University of Michigan football team , 1933 Ford was involved in the Boy Scouts of America , and earned that program 's highest rank , Eagle Scout
. He is the only Eagle Scout to have ascended to the U.S. Presidency . Ford attended Grand Rapids South High School , where he was a star athlete and captain of
the football team . In 1930 , he was selected to the All - City team of the Grand Rapids City League .
</item 18>

<item 19>
Gerald Ford
Ford carried 27 states versus 23 carried by Carter . Had Ford won the election , the provisions of the 22nd Amendment would have disqualified him from running
in 1980 , because he had served more than two years of Nixon 's remaining term . Post-presidency ( 1977 -- 2006 ) ( edit ) Activity ( edit ) The Nixon pardon
controversy eventually subsided . Ford 's successor , Jimmy Carter , opened his 1977 inaugural address by praising the outgoing President , saying , `` For
myself and for our Nation , I want to thank my predecessor for all he has done to heal our land . '' Ford remained relatively active in the years after his
presidency . He continued to make appearances at events of historical and ceremonial significance to the nation , such as presidential inaugurals and memorial
services . In January 1977 , he became the president of Eisenhower Fellowships in Philadelphia , then served as the chairman of its board of trustees from 1980
to 1986 .
</item 19>

<item 20>
Gerald Ford’s 1975 stumble exiting Air Force One in Austria, repeatedly parodied by Chevy Chase, reinforced his “klutz” image; his Everyman persona also
reflected comparisons with Nixon, Midwestern reserve, and self-deprecation. He belonged to numerous civic and veterans’ organizations. Initiated as a Freemason
in 1949, he became a 33° Scottish Rite Mason in 1962, served as DeMolay honorary Grand Master (1975–77),
</item 20>
=== END ITEM id=b082d66aade14566 ===

=== ITEM id=302dc0f3e4044c23 ===
Gold sentences and facts:
Sentence 0: On May 1 , 2017 , Slasher began filming a second season in Orangeville , Ontario , Canada . Shaftesbury Films confirmed that the series will not be returning to Super Channel or Chiller for a second season . However , Netflix acquired the rights to the second season . The second season was released via Netflix on October 17 , 2017 .
  Fact 0.0: Slasher began filming a second season on May 1, 2017.
  Fact 0.1: Slasher filmed its second season in Orangeville, Ontario, Canada.
  Fact 0.2: Shaftesbury Films confirmed that Slasher will not return to Super Channel or Chiller for a second season.
  Fact 0.3: Netflix acquired the rights to the second season of Slasher.
  Fact 0.4: The second season of Slasher was released via Netflix on October 17, 2017.
Sentence 1: The first season , retroactively subtitled The Executioner , was produced in association with the Canadian network Super Channel , Slasher was the first original series by U.S. TV channel Chiller , which premiered the series on Friday , March 4 , 2016 , at 9 : 00 pm EST . Super Channel aired the show 's Canadian premiere on April 1 , 2016 . The series first season , which centered on a mysterious figure billed as `` The Executioner '' terrorizing the fictional town of Waterbury , Canada , was filmed between July and October 2015 in Sudbury , Parry Sound , and Sault Ste . Marie , Ontario .
  Fact 1.0: The first season of Slasher, retroactively subtitled The Executioner, was produced in association with the Canadian network Super Channel.
  Fact 1.1: Slasher was the first original series by U.S. TV channel Chiller.
  Fact 1.2: Chiller premiered the series on Friday, March 4, 2016, at 9:00 pm EST.
  Fact 1.3: Super Channel aired the show's Canadian premiere on April 1, 2016.
  Fact 1.4: The first season of Slasher centered on a mysterious figure billed as 'The Executioner'.
  Fact 1.5: The Executioner terrorized the fictional town of Waterbury, Canada.
  Fact 1.6: The first season was filmed between July and October 2015.
  Fact 1.7: The first season was filmed in Sudbury, Parry Sound, and Sault Ste. Marie, Ontario.

Retrieved items:
<item 1>
Slasher (TV series)
However , Netflix acquired the rights to the second season . The second season was released via Netflix on October 17 , 2017 . Reception ( edit ) Slasher has
received positive reviews . Zap2it called the series `` a whole lot of fun '' and `` something for everyone , '' praising the series ' anthology nature , its
cast of characters , storyline , plot twists , bloody violence , and even the series - within - the - series Falcon Husbandry ( shown as a favorite of Robin and
Justin 's in Episode 2 ) . Bloody Disgusting awarded the show four skulls out of five , praising Katie McGrath as a great `` protagonist and possible final girl
'' and the series ' decision to feature an adult cast , rather than teenagers , with well - developed characters and a `` decidedly classic '' presentation . On
the occasion of Slasher 's Super Channel premiere , The Globe and Mail 's John Doyle , while remarking that it `` is no masterpiece of horror , nor was it meant
to be , '' called the show `` very well - crafted , '' praising its `` exceptional cast '' and tight pacing , and noting fans of gory horror will appreciate its
bloody scenes .
</item 1>

<item 2>
Slasher (TV series)
Aaron Martin , the series ' creator / producer , acknowledged gaining inspiration for the format from American Horror Story , stating that , should Slasher have
subsequent seasons , the AHS style of self - contained storylines would be used along with , ideally , the reliance on as many actors from previous seasons as
possible to portray brand new roles . Martin aims to tell `` a modern - day monster story '' in Slasher , combining three of his favorite genres : The
contemporary murder mystery ( a la Broadchurch ) , the works of Agatha Christie ( one of Martin 's favorite crime writers ) , and the classic slasher films he
grew up with . In terms of the latter , Martin has specifically cited the influences of Halloween and It Follows in Slasher 's use of a mysterious singular
embodiment that is responsible for a series of killings .
</item 2>

<item 3>
Slasher (TV series)
The Futon Critic . July 28 , 2016 . Retrieved March 6 , 2016 . ^ Jump up to : `` Lights , camera , action ... ' Slasher ' TV series begins filming in
Orangeville '' . Orangeville Banner . May 1 , 2017 . Retrieved May 2 , 2017 . ^ Jump up to : `` Slasher returns for a second season '' . Playback Online . May 9
, 2017 . Retrieved September 29 , 2017 . Jump up ^ Moore , Kasey ( September 20 , 2017 ) . `` October 2017 New Netflix Releases '' . WhatsonNetlix . Retrieved
September 20 , 2017 . Jump up ^ Urqyhart - White , Alaina ( October 17 , 2017 ) . `` Is ' Slasher 2 : Guilty Party ' A True Story ? The Netflix Series Honors
Some Legendary Horror Classics '' . Bustle . Retrieved October 18 , 2017 . ^ Jump up to : Patrick Hipes .
</item 3>

<item 4>
Slasher (TV series)
WhatsonNetlix . Retrieved September 20 , 2017 . External links ( edit ) Official website Slasher on IMDb Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Slasher_(TV_series)&oldid=819375334 '' Categories : 2010s American drama television series 2016 American television
series debuts American anthology television series American drama television series American horror fiction television series American mystery television series
English - language television programs Serial drama television series Thriller television series 2010s Canadian drama television series 2016 Canadian television
series debuts Canadian horror fiction television series Super Channel shows Hidden categories : CS1 German - language sources ( de ) CS1 maint : Unfit url Pages
using infobox television with editor parameter Talk Contents About Wikipedia Deutsch Español Français Italiano Português Русский 中文 Edit links This page was
last edited on 9 January 2018 , at 01 : 07 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By
using this site , you agree to the Terms of Use and Privacy Policy .
</item 4>

<item 5>
Slasher (TV series)
Super Channel aired the show 's Canadian premiere on April 1 , 2016 . The series first season , which centered on a mysterious figure billed as `` The
Executioner '' terrorizing the fictional town of Waterbury , Canada , was filmed between July and October 2015 in Sudbury , Parry Sound , and Sault Ste . Marie
, Ontario . On May 1 , 2017 , Slasher began filming a second season in Orangeville , Ontario , Canada . The licensing rights for the second season was acquired
by Netflix . The season was released as a `` Netflix Original '' title in various countries on October 17 , 2017 . The second season titled Slasher : Guilty
Party is centered on a group of former summer camp counselors who return to an isolated campground in order to bury their sins of the past , before being
targeted , one by one , by an unknown killer .
</item 5>

<item 6>
Slasher (TV series)
Awards and accolades ( edit ) Year Award Nominee ( s ) Result 2017 5th Annual Canadian Screen Awards Best TV Movie or Limited Series Slasher Nominated Best
Direction in a Dramatic Program or Limited Series Nominated Best Writing in a Dramatic Program or Limited Series Nominated Best Performance by an Actor in a
Leading Role in a Dramatic Program or Limited Series Steve Byers Nominated Best Performance by an Actress in a Featured Supporting Role in a Dramatic Program or
Series Wendy Crewson Won International broadcast ( edit ) On May 25 , 2016 , the entire first season of Slasher became available to stream instantly on Netflix
US . On October 17 , 2017 , the full second season of Slasher became available to stream on Netflix in various countries . References ( edit ) Jump up ^
Brzoznowski , Kristin . `` Super Channel Sets April Premiere for Original Series Slasher '' . TVDrama.ws . World Screen ( WSN Inc . ) . Retrieved 6 March 2016 .
^ Jump up to : `` Chiller and Shaftesbury Announce Start of Production and Cast for `` Slasher '' `` .
</item 6>

<item 7>
Slasher (TV series)
of seasons No. of episodes 16 ( list of episodes ) Production Executive producer ( s ) Aaron Martin Greg Phillips Jonathan Ford Christina Jennings Scott Garvie
Location ( s ) Ontario , Canada Editor ( s ) Erin Deck Camera setup Single - camera Running time 46 - 53 minutes Production company ( s ) Shaftesbury Films
Super Channel ( season 1 ) TVA Group ( season 2 ) Distributor Content Media Corporation Release Original network Super Channel ( Canada , season 1 ) Chiller (
USA , season 1 ) Netflix ( season 2 ) Original release March 4 , 2016 ( 2016 - 03 - 04 ) -- present External links Website www.netflix.com/title/80105452
Slasher is a Canadian television horror anthology series created by Aaron Martin . The first season , retroactively subtitled The Executioner , was produced in
association with the Canadian network Super Channel , Slasher was the first original series by U.S. TV channel Chiller , which premiered the series on Friday ,
March 4 , 2016 , at 9 : 00 pm EST . Super Channel aired the show 's Canadian premiere on April 1 , 2016 .
</item 7>

<item 8>
Slasher (TV series)
Slasher ( TV series ) - wikipedia Slasher ( TV series ) Jump to : navigation , search Slasher Genre Anthology Horror Slasher Drama Created by Aaron Martin
Starring Katie McGrath Brandon Jay McLaren Steve Byers Patrick Garrow Dean McDermott Leslie Hope Lovell Adams - Gray Jim Watson Christopher Jacot Paulino Nunes
Ty Olsson Joanne Vannicola Sebastian Pigott Madison Cheeatow Melinda Shankar Kaitlyn Leeb Rebecca Liddiard Paula Brancati Composer ( s ) Shawn Pierce Country of
origin Canada Original language ( s ) English No. of seasons No.
</item 8>

<item 9>
Slasher (TV series)
Contents ( hide ) 1 Background 2 Plot 2.1 Season 1 : The Executioner ( 2016 ) 2.2 Season 2 : Guilty Party ( 2017 ) 3 Cast and characters 3.1 Recurring cast
members 3.2 Season 1 : The Executioner 3.2. 1 Main 3.2. 2 Recurring 3.3 Season 2 : Guilty Party 4 Episodes 4.1 Season 1 : The Executioner ( 2016 ) 4.2 Season 2
: Guilty Party ( 2017 ) 5 Development and production 6 Reception 6.1 Awards and accolades 7 International broadcast 8 References 9 External links Background (
edit ) Slasher employs a season - long anthology format , with an overarching mystery storyline that will be resolved upon the season 's conclusion .
</item 9>

<item 10>
Slasher (TV series)
5 5 `` Ill - Gotten Gains '' Craig David Wallace Aaron Martin March 25 , 2016 ( 2016 - 03 - 25 ) 0.053 June 's rotted remains are discovered . Cam and Sarah
argue over suspicions each other have about the killer ; Alan learns about the argument and advises Sarah to be careful . Sarah and Robin discover a `` murder
kit '' in Alan 's church office , later discovering Alan needs the contents for a BDSM session . Sarah discovers her parents ' sex videos feature a young Tom
Winston . Alison asks The Executioner on - air for an interview who obliges and , in full costume , speaks with Alison at an abandoned foundry . Alison confides
to Lisa Ann that she fabricated evidence in the Bulletin that tied Benny Peterson to his daughter 's disappearance . Heading to New York , Alison gets into a
courtesy limo driven by the Executioner , who takes her back to the foundry and slashes her throat ; her head is later found in a restaurant 's deep fryer as
punishment for her greed .
</item 10>

<item 11>
Slasher (TV series)
They 're all bright eyed , bushy tailed , ready to live an alternative lifestyle in the midst of nature . Quite different from how it is now . Especially with a
chainsaw revving in the distance . Renée finds a box of things from 2012 marked Camp Motega . She looks through it and comes across the files of the group of
friends , from Andi ( Rebecca Liddiard ) to Talvinder to Dawn and the rest . And then we see Wren . Outside the killer , covered in blood , arrives on
snowmobile . He runs Mark down hard . Then he puts a couple bullets into Renée as she runs away . She does n't make it very far . The killer takes the file from
her , then we hear the sounds of him running her over , the wet sounds of the blood , her last scream . 15 7 `` Dawn of the Dead '' Felipe Rodriguez Amanda
Fahey October 17 , 2017 ( 2017 - 10 - 17 ) Five years ago , Talvinder ( Melinda Shankar ) and Dawn ( Paula Brancati ) are close .
</item 11>

<item 12>
Slasher (TV series)
Four weeks later , a reconciled Sarah and Dylan leave Waterbury , with Robin showing their former house to two prospective buyers and their young daughter , who
snaps the neck of a stray cat in the yard . Season 2 : Guilty Party ( 2017 ) ( edit ) No . overall No. in season Title Directed by Written by Original air date
9 `` Six Feet Under '' Felipe Rodriguez Aaron Martin October 17 , 2017 ( 2017 - 10 - 17 ) Five years ago , a group of six summer camp counselors , Peter , Dawn
, Noah , Susan , Andi and Talvinder drive beyond camp limits to party . That night , Susan tells the group that she 's found a good swimming hole , so the group
follows her , but only Talivinder is excited about the find until she reaches the clearing , finding it lined with torches as Andi informs her that she is going
to stand trial for being ' a nasty bitch ' . The other five members then drag what they think to be Talivinder 's dead body into the woods , until at the place
where they plan to hide her body she regains consciousness .
</item 12>

<item 13>
Slasher (TV series)
Saving Hope , Degrassi : The Next Generation , Being Erica ) . Though the script did not receive immediate interest , Shaftesbury Films would discover and
option it to prospective broadcasters . The script would land at Canadian premium network Super Channel , who , their interest piqued in part by Slasher 's
fixed - end format , would order it as a series . The American network Chiller , which specializes in the horror / thriller genre , would join in production
sometime after Super Channel ; Slasher would be Chiller 's first foray into original scripted series content . Production on Slasher 's 8 - episode first season
was announced on July 28 , 2015 , with filming taking place between then and October 2015 . Three Northern Ontario municipalities -- the cities of Sudbury and
Sault Ste . Marie and the town of Parry Sound -- would stand in for the show 's fictitious location , the town of Waterbury . A first trailer for the series
would be released on November 26 , 2015 .
</item 13>

<item 14>
Slasher (TV series)
While Peter wants to take her to the hospital , Dawn refuses to let him take her and Noah tackles him , holding him down while Dawn drags Talivinder away . In
the present , the five counselors are burdened by the guilt of what happened , and must return to the former camp , now a commune , to remove and destroy
Talivinder 's body when they learn that a resort is going to built on the land , running the risk of having the body be discovered . The group gets a ride up to
the commune thanks to the outfitter Gene and his snowmobiles . The people there , Antoine and Renee , the founders of the commune , and Mark , Glen , Judith ,
Wren , and Kiera , the communes members , are surprised that they have decided to visit in winter . Gene is killed when he goes to the isolated sauna and is
surprised by a parka - clad person wielding a chainsaw . When the former counselors go to the site where Talivinder 's body was supposed to be hidden , they
find it has disappeared .
</item 14>

<item 15>
Slasher (TV series)
Showbuzzdaily . Archived from the original on April 16 , 2016 . Retrieved May 8 , 2016 . CS1 maint : Unfit url ( link ) Jump up ^ Pucci , Douglas ( April 18 ,
2016 ) . `` Friday Final Nationals : CBS and ABC Lead Prime Time '' . Programming Insider . Retrieved May 8 , 2016 . Jump up ^ Mario Giglio ( November 27 , 2015
) . `` Slasher : Erster Trailer zur Horrorserie von Chiller '' . Serienjunkies . Jump up ^ `` Aaron Martin Talks Slasher 's First Season And Teases The Finale ,
'' from TheTeleVixen , 4 / 15 / 2016 Jump up ^ `` ' Slasher ' : Guts & gore galore and 5 more reasons to watch Chiller 's first scripted series '' . Zap2it.com
. March 4 , 2016 . Retrieved March 27 , 2016 .
</item 15>

<item 16>
Slasher (TV series)
Not wanting to have the show 's killer be `` a mythological creature '' ( as he feels the killers in most slasher films do not have much mystery surrounding
them ) , Martin also uses elements of the traditional whodunit in Slasher : The show 's characters , many of whom have mysterious backgrounds -- and their own
reasons for possibly being the killer -- are featured , explored , and eliminated from consideration , one by one ( either through death or the natural
deductive process ) , until the `` all too human '' killer and their motivations for their actions are revealed . Plot ( edit ) Season 1 : the Executioner (
2016 ) ( edit ) Slasher 's 8 - episode first season centers around Sarah Bennett who , with husband Dylan , moves back to the town of her birth , Waterbury ( a
fictional town in Canada ) , and into her parents ' former home . It was in that house on Halloween Night 1988 where both of her parents , Bryan and Rachel ,
were murdered . Rachel was pregnant with Sarah at the time of her murder , with police discovering the killer holding Rachel 's newborn baby after the slayings
.
</item 16>

<item 17>
Slasher (TV series)
Season 2 : Guilty Party ( 2017 ) ( edit ) Slasher 's 8 - episode second season centers around a horrific secret that a group of former summer camp counselors
have buried long ago . Due to a changing circumstance , they must return to their resort in the dead of winter to retrieve the body of Talvinder , whom they
murdered while they were camp counsellors , five years earlier . They get surprised when they ca n't find the body at the campsite . Later , the group start
dying one by one at the hands of a mysterious person wearing a parka , which also alerts the second group of counselors at the resort . Eventually , it 's
revealed that Judith is the killer , and another character , Wren , is actually Owen `` Wren '' Turnbull , her son who committed suicide after being framed for
Talvinder 's murder , and is a figment of Judith 's imagination . Owen wrote a letter to his mother , asking her to get justice for him before hanging himself .
</item 17>

<item 18>
Slasher (TV series)
Twitter.com . Retrieved 2016 - 08 - 17 . ^ Jump up to : `` Slasher Premieres With Two Back - to - Back Episodes , '' from TheTeleVixen.com , 3 / 2 / 2016 ^ Jump
up to : Recap for Slasher Season 1 , Episode 3 from ChillerTV.com ^ Jump up to : Mario Giglio . `` Slasher : Chiller stellt Cast seiner Horrorserie auf '' .
Serienjunkies ( in German ) . Jump up ^ Recap of Chiller Season 1 , Episode 6 from ChillerTV.com ^ Jump up to : `` John Doyle : If gore 's your thing , Slasher
will slay you , '' from The Globe and Mail , 4 / 3 / 2016 Jump up ^ `` Erin Karpluk Ventures Into New Territory on ' Slasher ' , '' from TheTelevixen.com , 3 /
25 / 2016 Jump up ^ Recap of Slasher Season 1 , Episode 2 from ChillerTV.com ^ Jump up to : Metcalf , Mitch ( March 7 , 2016 ) .
</item 18>

<item 19>
Slasher (TV series)
^ Jump up to : Patrick Hipes . `` Chiller Unveils First Original Series ' Slasher ' , More New Movies '' . Deadline Hollywood . ^ Jump up to : `` Slasher
delivers a good old - fashioned murder mystery , '' from The TV Junkies , 3 / 3 / 2016 ^ Jump up to : `` A Conversation with ' Slasher ' Creator Aaron Martin ,
'' from TheTelevixen , 3 / 4 / 2016 ^ Jump up to : `` Katie McGrath , Brandon Jay McLaren , Wendy Crewson & More To Star In Chiller 's Anthology Series '
Slasher ' '' . TVWise . Jump up ^ Apr 1 ( 2016 - 04 - 01 ) . `` Steve Byers on Twitter : `` Welcome to Waterbury Canada . # Slasher starts any minute on @
SuperChannel @ SlasherSeries '' . Twitter.com . Retrieved 2016 - 08 - 17 .
</item 19>

<item 20>
Slasher (TV series)
A first trailer for the series would be released on November 26 , 2015 . Unlike most TV series that film their episodes in order , Slasher , under the direction
of Craig David Wallace , was shot as if it were a `` super-sized '' movie : Scenes from multiple episodes were shot at the same time , with the availability of
locations and cast being factored in . The out - of - order schedule allowed the actors to know of their characters ' fates , especially those who had to film
their death scenes one day but return later to film earlier scenes as necessary . As an example of this , Martin cited Mark Ghanimé 's first day on set , when
his character , Justin Faysal , was laid out in a casket for a scene early in Slasher 's third episode ( Justin 's death , which took place in Episode 2 , would
be filmed later on ) . On May 1 , 2017 , Slasher began filming a second season in Orangeville , Ontario , Canada . Shaftesbury Films confirmed that the series
will not be returning to Super Channel or Chiller for a second season .
</item 20>
=== END ITEM id=302dc0f3e4044c23 ===

=== ITEM id=89174334a5c169d1 ===
Gold sentences and facts:
Sentence 0: The Nashville Tribute Band is a Mormon music group founded by Jason Deere and Dan Truman, the pianist of the popular country group Diamond Rio.
  Fact 0.0: The Nashville Tribute Band is a Mormon music group.
  Fact 0.1: The Nashville Tribute Band was founded by Jason Deere.
  Fact 0.2: The Nashville Tribute Band was founded by Dan Truman.
  Fact 0.3: Dan Truman is the pianist of the popular country group Diamond Rio.
Sentence 1: Diamond Rio is an American country and Christian country music band.
  Fact 1.0: Diamond Rio is an American country music band.
  Fact 1.1: Diamond Rio is a Christian country music band.
Sentence 2:  The band was founded in 1982 as an attraction for the Opryland USA theme park in Nashville, Tennessee, and was originally known as the Grizzly River Boys, then the Tennessee River Boys.
  Fact 2.0: Diamond Rio was founded in 1982.
  Fact 2.1: Diamond Rio was founded as an attraction for the Opryland USA theme park in Nashville, Tennessee.
  Fact 2.2: Diamond Rio was originally known as the Grizzly River Boys.
  Fact 2.3: Diamond Rio was later known as the Tennessee River Boys.

Retrieved items:
<item 1>
Scott Weiland and the Wildabouts
Scott Weiland and the Wildabouts (sometimes billed simply as The Wildabouts) were a rock and roll band formed sometime around 2012 by former Stone Temple Pilots
and Velvet Revolver lead singer Scott Weiland, along with bassist Tommy Baker, guitarist Jeremy Brown, and multi-instrumentalist Doug Grean.

 The Wildabouts were marred with several roster changes (including the death of guitarist Jeremy Brown) and ultimately disbanded after Weiland's sudden death on
a tour bus in late 2015.
</item 1>

<item 2>
Creedence Clearwater Revisited
Creedence Clearwater Revisited is an American rock band formed in 1995 by two former members of Creedence Clearwater Revival – a much more well-known band with
a very similar name.

 It is known for playing the music that was originally made famous by Creedence Clearwater Revival.

 The two common band members are Stu Cook (bass) and Doug "Cosmo" Clifford (drums).
</item 2>

<item 3>
Grizzly River Run
Grizzly River Run is located at Disney California Adventure at the Disneyland Resort in Anaheim, California.

 It is similar to Kali River Rapids in Disney's Animal Kingdom but distinctive as the rafts are engineered to spin as they descend chutes.

 The attraction's name comes from Grizzly Peak, the bear shaped mountain that the rapids flow around.

 It was designed by Walt Disney Imagineering and constructed by Intamin.
</item 3>

<item 4>
The Studdogs
The Studdogs was a rock band from Orlando, Florida.

 The band's music contains elements of punk, blues rock, garage rock, and noise rock.

 The band was formed in 2000 and stayed active until 2005.

 They released a lot of material, particularly the full-length album, "The Gospel According to the Studdogs" and the 7" vinyl 3-song EP, and gained local and
national notoriety.

 They were featured in several national music magazines, including Magnet and Amplifier.

 Comparisons were made to the Stooges, Dead Boys, and it was said they sounded "like absolute victory by way of slurring, Rolling Stones-y garage rock from
nowhere in particular."

 Their drunken, abrasive live shows often ended with someone bleeding or being thrown out of the venue.

 Their live shows were said to be "what Howling Wolf would sound like through a wall of noise and distortion."
</item 4>

<item 5>
Souther–Hillman–Furay Band
The Souther Hillman Furay Band (SHF) was a country rock supergroup led by singer-songwriters Richie Furay (Buffalo Springfield, Poco), Chris Hillman (The Byrds,
The Flying Burrito Brothers, Manassas), and J.D. Souther (Longbranch Pennywhistle, noted songwriter for Linda Ronstadt and the Eagles).

 The band recorded two albums during the 1970s before breaking up due to disagreements between the members.
</item 5>

<item 6>
List of Pixies tribute albums
A number of tribute albums to the Pixies, an American alternative rock band, have been recorded since the band's break-up in 1993.

 Artists featured on the albums range from American rock bands, such as Weezer, OK Go and Eve 6, to lesser-known European bands.

 The first widely released Pixies tribute album, "Death to the Pixies—We're Better!"

, was released in February 1998 as the result of a Pixies cover contest in the Netherlands that was launched by the magazine Oor, the radio station VPRO and the
record label Play It Again Sam.
</item 6>

<item 7>
The entries profile rock, punk, and metal albums, bands, and musicians. Fuel’s *Puppet Strings* (2014) reunited singer Brett Scallions but featured none of the
prior album’s recording personnel. Jizzy Pearl sang on Quiet Riot’s *10* and L.A. Guns’ *Shrinking Violet*. Other subjects include J. Geils Band, Green Day side
projects and collaborators, Glassjaw and Daryl Palumbo, Clearview 77, Sons of Abraham,
</item 7>

<item 8>
The Studdogs
The band was signed by Orange Recordings in Los Angeles and toured all over the country, sharing bills with the Demolition Doll Rods, Bob Log III, The
Fleshtones, and Immortal Lee County Killers and a one-time show with the Suicide Girls Burlesque Tour in Orlando.

 While in the Studdogs, Rich Evans began promoting concerts under the tag "Mutiny Productions".

 He now heads the independent "Florida's Dying" label, promoting and releasing material from the Florida-underground music scene.

 Kyle Justin joined the band on drums in early 2002 to replace Jason, who was moving to Texas.

 Kyle vacated his position as drummer in 2003 to pursue a music career in Los Angeles.

 Eric Gebhardt left the band in 2005 to pursue a solo career under the alias Red Mouth.
</item 8>

<item 9>
Confederate Railroad
Confederate Railroad is an American country rock–Southern rock band founded in 1987 in Marietta, Georgia, by Danny Shirley (lead vocals, rhythm guitar), Michael
Lamb (lead guitar), Mark Dufresne (drums), Chris McDaniel (keyboards), Warren "Gates" Nichols (steel guitar) and Wayne Secrest (bass guitar).

 After serving as a backing band for outlaw country acts David Allan Coe and Johnny Paycheck, the band signed to a recording contract with Atlantic Records,
releasing their self-titled debut album that year.

 In the 1990s, they released four more albums for Atlantic.
</item 9>

<item 10>
Renegades (band)
Renegades were a British rock band (not to be confused with the sixties band "The Renegades"), which started out as a side-project from two members of the band
Feeder, featuring guitarist Grant Nicholas and bassist Taka Hirose, before becoming a pseudonym name for Feeder themselves.

 Nicholas formed Renegades alongside Hirose with Karl Brazil from Ben's Brother, who completed the group and a 4-track EP was then recorded.

 Soon later, Renegades became an alternative name for Feeder at various concerts where they would play an entire show pretending not to be Feeder, but a
different band with the same members.

 If Feeder songs released before the "Renegades" album were to be played, the band would announce that they're covering Feeder songs.

 Grant Nicholas once introduced "Tangerine" as "A cover of a song from a band we know".
</item 10>

<item 11>
Brother Clyde (album)
Brother Clyde is the debut studio album from alternative rock group Brother Clyde.

 It is the first side-project from country music singer Billy Ray Cyrus.

 The album features duets with Cyrus' son Trace Cyrus as well as Dolly Parton, who Cyrus said "wanted to rock."

 It was released on August 10, 2010.

 Its first single, "Lately", which features rapper King Phaze, was issued to digital retailers on June 29, 2010, and a music video, which was directed by Cyrus,
was released for the song in July 2010.
</item 11>

<item 12>
Beasts of Bourbon
Beasts of Bourbon are an Australian alternative rock, blues rock band formed in August 1983, with James Baker on drums (ex-Hoodoo Gurus), Spencer P. Jones on
guitar (The Johnnys), Tex Perkins on vocals (Dum Dums), Kim Salmon on guitar and Boris Sujdovic on bass guitar (both ex-The Scientists).

 Except for mainstays, Jones and Perkins, the line-up has changed as the group splintered and reformed several times.

 Their debut album, "The Axeman's Jazz" (July 1984), was the best selling Australian alternative rock album for 1984.

 Their debut single, "Psycho", is a cover version of the Leon Payne original, and was the best selling Australian alternative rock single for that year.

 However the group disbanded by mid-1985 and each member pursued other musical projects.

 They reformed in 1987 and issued a second album, "Sour Mash", in December 1988 on Red Eye Records.

 According to rock music historian, Ian McFarlane, it "virtually redefined the parameters of guitar-based rock'n'roll.
</item 12>

<item 13>
The material covers country, country-rock, folk-rock and bluegrass artists and releases. Oak Ridge Boys’ 2009 *The Boys Are Back* marked a return to secular
country, led by a White Stripes cover. Richie Furay helped form Buffalo Springfield and Poco, later joining the Souther–Hillman–Furay Band; Poco’s debut
featured his “Pickin’ Up the Pieces.” Other subjects include Buffalo Springfield’s final album, the Lonesome Pine F
</item 13>

<item 14>
The J. Geils Band
The J. Geils Band was an American rock band formed in 1968, in Worcester, Massachusetts, under the leadership of guitarist John "J." Geils.

 The other band members included vocalist Peter Wolf, harmonica player Richard "Magic Dick" Salwitz, drummer Stephen Bladd, vocalist/keyboardist Seth Justman
and bassist Danny Klein.

 Wolf and Justman served as principal songwriters.

 The band played R&B-influenced blues rock during the 1970s and soon achieved commercial success before moving towards a more mainstream radio-friendly sound in
the early 1980s, which brought the band to its commercial peak.

 After Wolf left the band in 1983 to pursue a solo career, the band released one more album in 1984 with Justman on lead vocals before breaking up in 1985.

 Beginning in 1999, the band had several reunions prior to the death of its namesake founder J. Geils on April 11, 2017.
</item 14>

<item 15>
The Hillmen (album)
The Hillmen is a studio album by The Hillmen, a southern California bluegrass band originally known as The Golden State Boys.

 The Hillmen consisted of Chris Hillman (later of The Byrds, The Flying Burrito Brothers, Manassas and The Desert Rose Band) on mandolin, country
singer/songwriter Vern Gosdin on guitar and lead vocals, his brother Rex Gosdin on double bass, and Don Parmley (later of the Bluegrass Cardinals) on banjo.
</item 15>

<item 16>
Diamond Rio
Diamond Rio is an American country and Christian country music band.

 The band was founded in 1982 as an attraction for the Opryland USA theme park in Nashville, Tennessee, and was originally known as the Grizzly River Boys, then
the Tennessee River Boys.

 It was founded by Matt Davenport, Danny Gregg, and Ty Herndon, the last of whom became a solo artist in the mid-1990s.

 After undergoing several membership changes in its initial years, the band has consisted of the same six members since 1989: Marty Roe (lead vocals, rhythm
guitar), Gene Johnson (mandolin, guitar, fiddle, tenor vocals), Jimmy Olander (lead guitar, Dobro, banjo), Brian Prout (drums), Dan Truman (keyboards, organ,
synthesizer), and Dana Williams (bass guitar, baritone vocals).
</item 16>

<item 17>
Rivermaya
Rivermaya is a Filipino rock band.

 Formed in 1994, it is one of several bands who spearheaded the 1990s Philippine alternative rock explosion.

 Rivermaya is currently composed of original members Mark Escueta and Nathan Azarcon, together with Mike Elgar and Ryan Peralta.

 Former original members include Rico Blanco, who had been the original songwriter of the band and vocalist Bamboo Mañalac, who later formed the band Bamboo and
later went on his solo career.

 Rivermaya is listed as the twentieth biggest-selling artists/act in the Philippines as of present.
</item 17>

<item 18>
Nashville Tribute Band
The Nashville Tribute Band is a Mormon music group founded by Jason Deere and Dan Truman, the pianist of the popular country group Diamond Rio.
</item 18>

<item 19>
Bullmoose
Bullmoose (aka Zach Dobbins) is a Canadian rock band formed in Elgin, Ontario in 1996.

 Three of the original members continue in the band, which today is based in Montreal.

 They include twin brothers Jeff Cowan (drums/vocals) and Seamus Cowan (bass/vocals) from Westport, Ontario and Eric Lawrance (guitar/vocals) from Delta,
Ontario, who launched the band when they attended school at Montreal.

 The band performs in the rock music genre, citing experimental influences of the late 1960s and early 1970s.
</item 19>

<item 20>
The Pilgrims (band)
The Pilgrims are an alternative rock band from Windsor, Vermont.

 Seven Days contributor Dan Bolles compared their style to alt-punk and indie rock, while John Powell, writing for www.angelica-music.com, has likened them to
rock and roll bands from the 1960s and 1970s.

 They are part of the Windsor, VT music collective What Doth Life, which has released albums by The Pilgrims, Giant Travel Avant Garde, Derek and The Demons,
Carton, and Luke Chrisinger.
</item 20>
=== END ITEM id=89174334a5c169d1 ===

=== ITEM id=43d811d5776bef94 ===
Gold sentences and facts:
Sentence 0: Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.
  Fact 0.0: Ted Kooshian was born October 8, 1961.
  Fact 0.1: Ted Kooshian is an American jazz pianist.
  Fact 0.2: Ted Kooshian is an American jazz keyboardist.
  Fact 0.3: Ted Kooshian is an American jazz composer.
  Fact 0.4: Ted Kooshian has performed with Aretha Franklin.
  Fact 0.5: Ted Kooshian has performed with Chuck Berry.
  Fact 0.6: Ted Kooshian has performed with Marvin Hamlisch.
  Fact 0.7: Ted Kooshian has performed with Sarah Brightman.
  Fact 0.8: Ted Kooshian has performed with Il Divo.
  Fact 0.9: Ted Kooshian has performed with Blood, Sweat, and Tears.
Sentence 1:  Hamlisch was one of only twelve people to win Emmy, Grammy, Oscar and Tony awards.
  Fact 1.0: Marvin Hamlisch was one of only twelve people to win Emmy, Grammy, Oscar and Tony awards.
Sentence 2:  This collection of all four is referred to as an "EGOT".
  Fact 2.0: The collection of all four awards (Emmy, Grammy, Oscar and Tony) is referred to as an 'EGOT'.

Retrieved items:
<item 1>
Toshi (musician)
Toshimitsu Deyama (出山利三 , Deyama Toshimitsu , born October 10, 1965 in Tateyama, Chiba) , known exclusively by his stage name Toshi, is a Japanese singer and
songwriter.

 He is best known as the lead vocalist and a co-founder of the heavy metal band X Japan, which disbanded in 1997.

 Toshi then went on to have an extensive solo career.

 In 2007, X Japan reunited and began an ongoing world tour in 2010.

 His distinctive, impassioned tenor vocals have been compared to those of Steve Perry.
</item 1>

<item 2>
List of James Tiptree Jr. Award winners
The following is a list of winners and shortlisted works of the James Tiptree Jr.

 Award, an annual literary prize for works of science fiction or fantasy that expand or explore one's understanding of gender.

 It was initiated in February 1991 by science fiction authors Pat Murphy and Karen Joy Fowler, and is awarded and discussed yearly at WisCon.
</item 2>

<item 3>
Academy Honorary Award
The Academy Honorary Award is often awarded in preference to those with noted achievements in motion pictures who have nevertheless never won an Academy Award.

 Thus, many of its recipients are Classic Hollywood stars, such as Lillian Gish, Barbara Stanwyck, Kirk Douglas, and Lauren Bacall.
</item 3>

<item 4>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 4>

<item 5>
List of awards and nominations received by Kim Tae-yeon
List of awards and nominations received by Kim Tae-yeon
</item 5>

<item 6>
Triple Crown of Acting
The Triple Crown of Acting is a term used in the American entertainment industry to describe actors who have won a competitive Academy Award, Emmy Award, and
Tony Award in the acting categories.

 23 people have achieved the triple crown of acting (14 women, 9 men).

 Helen Hayes' Emmy Award win on February 5, 1953, made her the first person to achieve the triple crown.

 Thomas Mitchell became the first man to achieve the triple crown with his Tony Award win later the same year on March 29, 1953.

 Hayes and Rita Moreno are the only triple crown winners in competitive acting categories who have also won a Grammy Award to complete the EGOT.
</item 6>

<item 7>
Peter C. Doherty
Peter Charles Doherty, (born 15 October 1940) is an Australian veterinary surgeon and researcher in the field of medicine.

 He received the Albert Lasker Award for Basic Medical Research in 1995, the Nobel Prize in Physiology or Medicine jointly with Rolf M. Zinkernagel in 1996 and
was named Australian of the Year in 1997.

 In the Australia Day Honours of 1997, he was named a Companion of the Order of Australia for his work with Zinkernagel.

 He is also a National Trust Australian Living Treasure.

 In 2009 as part of the Q150 celebrations, Doherty's immune system research was announced as one of the Q150 Icons of Queensland for its role as an iconic
"innovation and invention".
</item 7>

<item 8>
Leonard Cohen
Leonard Norman Cohen {'1': ", '2': ", '3': ", '4': "} (September 21, 1934 – November 7, 2016) was a Canadian singer, songwriter, musician, poet, novelist, and
painter.

 His work explored religion, politics, isolation, sexuality, and personal relationships.

 Cohen was inducted into the Canadian Music Hall of Fame, the Canadian Songwriters Hall of Fame, and the Rock and Roll Hall of Fame.

 He was a Companion of the Order of Canada, the nation's highest civilian honor.

 In 2011, Cohen received one of the Prince of Asturias Awards for literature and the ninth Glenn Gould Prize.
</item 8>

<item 9>
Philip K. Dick Award
The Philip K. Dick Award is a science fiction award given annually at Norwescon sponsored by the Philadelphia Science Fiction Society and (since 2005) supported
by the Philip K. Dick Trust, and named after science fiction and fantasy writer Philip K. Dick.

 It has been awarded since 1983, the year after Dick's death.

 Works that have received the award are identified on their covers as "Best Original SF Paperback".

 They are awarded to the best original paperback published each year in the US.
</item 9>

<item 10>
Ted Kooshian
Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin
Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.

 Kooshian has played in many Broadway pit orchestras, and has been a member of the Ed Palermo Big Band since 1994.

 Originally from San Jose, California, Kooshian has been performing since the 1980s.
</item 10>

<item 11>
Premio Lo Nuestro 2003
Premio Lo Nuestro 2003 was the 15th anniversary of the awards.

 the show was hosted by Mexican presenters Marco Antonio Regil and Adal Ramones.

 Juanes, Thalía, Marc Anthony, Pilar Montenegro, Sin Bandera, Banda el Recodo and other Latin music greats gave electrifying performances.

 In the show, there was 36 awards winners with 135 nominations.

 In Pop genre, Awards was given for : Album of the Year, Best Male Artist, Best Female Artist, Best Group or duo, Best New Artist and Song of the Year.

 In Rock Genre : Best Rock Album and Best rock Performer of the Year.

 In Tropical genre : Best Tropical Album of the Year, Best Tropical Male Artist, Best Tropical Female Artist, Best Tropical Group or Duo of the Year, Best
Tropical New Artist, Tropical Song of the Year, Best Merengue Performance, Best Salsa Performance and Best Traditional Performance.

 Juanes was the biggest winner of night, took home four awards Best Pop Male Artist, Best Music Video, Best Rock Performance, and Pop Song of the Year .
</item 11>

<item 12>
Marvin Hamlisch
Marvin Frederick Hamlisch (June 2, 1944August 6, 2012) was an American composer and conductor.

 Hamlisch was one of only twelve people to win Emmy, Grammy, Oscar and Tony awards.

 This collection of all four is referred to as an "EGOT".

 He is one of only two people (along with Richard Rodgers) to have won those four prizes and a Pulitzer Prize.
</item 12>

<item 13>
Grammy Award for Best Male Rap Solo Performance
The Grammy Award for Best Male Rap Solo Performance was an honor presented to male recording artists at the 45th Grammy Awards in 2003 and the 46th Grammy
Awards in 2004 for quality rap solo performances.

 The Grammy Awards, an annual ceremony that was established in 1958, and originally called the Gramophone Awards, are presented by the National Academy of
Recording Arts and Sciences of the United States to "honor artistic achievement, technical proficiency and overall excellence in the recording industry, without
regard to album sales or chart position".
</item 13>

<item 14>
Vladimir Ashkenazy
Vladimir Davidovich Ashkenazy (Russian: Влади́мир Дави́дович Ашкена́зи , "Vladimir Davidovich Ashkenazi"; born 6 July 1937) is an internationally recognized
solo pianist, chamber music performer, and conductor.

 He is originally from Russia and has held Icelandic citizenship since 1972.

 He has lived in Switzerland since 1978.

 Ashkenazy has collaborated with well-known orchestras and soloists.

 In addition, he has recorded a large storehouse of classical and romantic works.

 His recordings have earned him five Grammy awards plus Iceland's Order of the Falcon.
</item 14>

<item 15>
Lonesome Pine Fiddlers
This most talented family of musicians were the best, surpassed by none.

 Finally, on October 1, 2009, The Lonesome Pine Fiddlers got their due when they were inducted into the International Bluegrass Hall of Fame at the Ryman
Theater (the original home of the Grand Ole Opry).

 Bobby Osborne, Melvin Goins and Paul Williams were there to receive the bands award.

 In the crowd of a sold out theater was the son of Ezra Cline, Scotty Ireland Cline, who recalled being in that same theater as a child sitting on stage and
watching the Fiddlers play.

 (At the time, the Opry had bleachers for family just off stage).

 The final act of the evening at the IBMA Awards was the playing of "Pain in my Heart" by Osborne, Goins and Williams along with a Song from the Dillards, who
were also inducted the same evening.
</item 15>

<item 16>
1972 French Open – Men's Singles
Jan Kodes was the two-time defending champion, but lost in the quarterfinals to Patrick Proisy.
</item 16>

<item 17>
Kenny Hotz
Kenneth Joel "Kenny" Hotz is a Canadian comedy writer, producer, director, actor and comedian.

 Hotz is a "South Park" consultant and writer, creator/star of the Comedy Central television show "Kenny vs. Spenny", creator and writer of the FX series
"Testees", and the creator/star of "Kenny Hotz's Triumph of the Will".

 He has received numerous awards for his television work— from the Academy of Canadian Cinema & Television the Gemini Awards and the Canadian Comedy Awards—and
is a multiple-time film festival award-winner.

 He is also an award-winning "Vice" contributor and Gulf war photo-journalist.
</item 17>

<item 18>
Tatsuhiro Oshiro
Tatsuhiro Ōshiro (大城 立裕 , Ōshiro Tatsuhiro , born 19 September 1925) is a Japanese novelist and playwright.

 He was awarded the Akutagawa Prize in 1967 for his novella of the same year, "The Cocktail Party", which has been adapted for the stage and made into a film.

 Ōshiro has also been an innovator of the traditional Ryukyuan narrative dance form known as kumi odori.

 Having added twenty new pieces to the repertoire, Ōshiro is credited as having "single-handedly revived the genre that originated in the 18th century" by
incorporating Okinawa shibai (dramas in the Okinawan language) and distinctive rhythms to construct a fluid, hybrid cultural identity.

 His writings have been noted for making Okinawan culture and history accessible to Japanese readership, while his more popular works have been critically
praised for "offering an acute perspective on the psychological and moral implications of war and military occupation."
</item 18>

<item 19>
Premio Lo Nuestro 2003
In the Regional Mexican, Pilar Montenegro took three awards for Regional Mexican Song of the Year, Pop Song of the Year ("Quitame Ese Hombre"), and for Best
Regional Mexican Female Artist.

 In the tropical genre, Celia Cruz took home with four great awards of the night for Best Salsa Performance, Best Tropical Female Artist, Best Tropical Song of
the year and Tropical Album of the Year.

 At the night, the greatest performance was a medley of top Latin hits from the last 15 years, performed by the artists that made them famous, including Vikki
Carr, Son by Four, Los Ilegales, La Mafia, Luis Enrique, Wilfrido Vargas and Olga Tañón.

 There was a great tribute to Celia Cruz by the world-famous salsa group "Fania All-Stars", of which Cruz was a member during the 1970s, reunited for an
exclusive performance that rocked the house.
</item 19>

<item 20>
Academy Honorary Award
The Academy Honorary Award – instituted in 1948 for the 21st Academy Awards (previously called the Special Award, which was first presented in early 1929) – is
given annually by the Board of Governors of the Academy of Motion Picture Arts and Sciences (AMPAS) to celebrate motion picture achievements that are not
covered by existing Academy Awards, although prior winners of competitive Academy Awards are not excluded from receiving the Honorary Award.

 Unless otherwise specified, Honorary Award recipients receive the same gold Oscar statuettes received by winners of the competitive Academy Awards.

 Unlike the Special Achievement Award instituted in 1972 (and discontinued in 1995), those on whom the Academy confers its Honorary Award do not have to meet
"the Academy's eligibility year and deadline requirements."

 Like the Special Achievement Award, the Special Award and Honorary Award have been used to reward significant achievements of the year that did not fit in
existing categories, subsequently leading the Academy to establish several new categories, and to honor exceptional career achievements, contributions to the
motion picture industry, and service to the Academy.
</item 20>
=== END ITEM id=43d811d5776bef94 ===
