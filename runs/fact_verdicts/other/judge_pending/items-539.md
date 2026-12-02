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

=== ITEM id=39d2dfaac5106c64 ===
Gold sentences and facts:
Sentence 0: Queen Elizabeth II is the sovereign , and her heir apparent is her eldest son , Charles , Prince of Wales . Next in line after him is Prince William , Duke of Cambridge , the Prince of Wales 's elder son . Third in line is Prince George , the eldest child of the Duke of Cambridge , followed by his sister , Princess Charlotte and younger brother , Prince Louis . Sixth in line is Prince Henry of Wales , the younger son of the Prince of Wales . Any of the first six in line marrying without the sovereign 's consent would be disqualified from succession .
  Fact 0.0: Queen Elizabeth II is the sovereign.
  Fact 0.1: Charles, Prince of Wales, is the heir apparent to the sovereign, Queen Elizabeth II.
  Fact 0.2: Charles, Prince of Wales, is the eldest son of Queen Elizabeth II.
  Fact 0.3: Prince William, Duke of Cambridge, is next in line for succession after Charles, Prince of Wales.
  Fact 0.4: Prince William is the elder son of the Prince of Wales.
  Fact 0.5: Prince George is third in line for succession.
  Fact 0.6: Prince George is the eldest child of the Duke of Cambridge.
  Fact 0.7: Princess Charlotte follows Prince George in the line of succession.
  Fact 0.8: Princess Charlotte is the sister of Prince George.
  Fact 0.9: Prince Louis is the younger brother of Prince George.
  Fact 0.10: Prince Henry of Wales is sixth in line for succession.
  Fact 0.11: Prince Henry of Wales is the younger son of the Prince of Wales.
  Fact 0.12: Any of the first six in line to the throne who marries without the sovereign's consent would be disqualified from succession.

Retrieved items:
<item 1>
Succession to the British throne
Though the two remained illegitimate , an Act of Parliament passed in 1544 allowed reinserting them , providing further `` that the King should and might give ,
will , limit , assign , appoint or dispose the said imperial Crown and the other premises ... by letters patent or last will in writing . '' Mary and Elizabeth
, under Henry VIII 's will , were to be followed by descendants of the King 's deceased sister Mary Tudor , Duchess of Suffolk ( he however excluded his niece
Frances Brandon , Duchess of Suffolk ) . This will also excluded from the succession the descendants of Henry 's eldest sister Margaret Tudor , who were the
rulers of Scotland . Queen Elizabeth I enthroned in Parliament When Henry VIII died in 1547 , the young Edward succeeded him , becoming Edward VI . Edward VI
was the first Protestant Sovereign to succeed to the rule of England . He attempted to divert the course of succession in his will to prevent his Catholic half
- sister , Mary , from inheriting the throne . He excluded Mary and Elizabeth , settling on the Duchess of Suffolk 's daughter , Lady Jane Grey . Jane was also
originally excluded on the premise that no woman could reign over England .
</item 1>

<item 2>
Succession to the British throne
In February 1952 , on her accession , Elizabeth II was proclaimed as sovereign separately throughout her realms . In October 2011 , the heads of government of
all 16 realms agreed unanimously at a meeting held in Perth , Australia , to proposed changes to the royal succession laws that would see the order of
succession for people born after 28 October 2011 governed by absolute primogeniture -- wherein succession passes to an individual 's children according to birth
order , regardless of gender -- instead of male - preference primogeniture . They also agreed to lift a ban on those who marry Roman Catholics . The ban on
Catholics themselves was retained to ensure that the monarch would be in communion with the Church of England . The changes came into effect across the
Commonwealth realms on 26 March 2015 , after legislation was made according to each realm 's constitution . Following the changes coming into effect , the
positions of the first 27 in line remained unchanged , including Princess Anne and her children and grandchildren , until the birth of Princess Charlotte of
Cambridge on 2 May 2015 .
</item 2>

<item 3>
Succession to the British throne
A coronation is not necessary for a sovereign to reign ; for example , Edward VIII was never crowned , yet during his short reign was the undoubted king . See
also ( edit ) Biography portal Royalty portal United Kingdom portal Accession Declaration Act 1910 Alternative successions of the English crown British prince
British princess Family tree of the British royal family Jacobite succession List of descendants of George V List of heirs to the British throne List of heirs
to the English throne List of heirs of Scotland List of monarchs in the British Isles Patrilineal descent of Elizabeth II Posthumous birth Royal Succession Act
2013 ( New Zealand ) Royal Succession Bills and Acts Succession to the Crown Act 2013 ( United Kingdom ) Succession to the Crown Act 2015 ( Australia )
Succession to the Throne Act , 2013 ( Canada ) Perth Agreement 2011 and other articles , linked directly or indirectly -- Wikipedia book Notes ( edit ) Jump up
^ Succession to the Crown Act 2013 , s .
</item 3>

<item 4>
Succession to the British throne
Each of those countries has the same person as monarch and the same order of succession . In 2011 , the prime ministers of the realms agreed unanimously to
adopt a common approach to amending the rules on the succession to their respective Crowns so that absolute primogeniture would apply for persons born after the
date of the agreement , instead of male - preference primogeniture , and the ban on marriages to Roman Catholics would be lifted , but the monarch would still
need to be in communion with the Church of England . After the necessary legislation had been enacted in accordance with each realm 's constitution , the
changes took effect on 26 March 2015 . Contents ( hide ) 1 Current line of succession 2 History 2.1 England 2.2 Scotland 2.3 After the union of the crowns 2.3.
1 Stuarts 2.3.
</item 4>

<item 5>
Succession to the British throne
Edward died childless in 1972 . Edward 's abdication was `` a demise of the Crown '' ( in the words of the Act ) , and the Duke of York , his brother who was
then next in the line , immediately succeeded to the throne and to its `` rights , privileges , and dignities '' , taking the regnal name George VI . He in turn
was succeeded in 1952 by his own elder daughter , Elizabeth II . By that time the monarch of the United Kingdom no longer reigned in the greater part of Ireland
( which had become a republic in 1949 ) , but was the monarch of a number of independent sovereign states ( Commonwealth realms ) . Commonwealth realms ( edit )
Further information : Perth Agreement Elizabeth II at her coronation in 1953 , passing to the left of the Coronation Chair Each of the Commonwealth realms has
the same person as monarch and , to maintain that arrangement , they have agreed to continue the same line of succession ; some realms do so through domestic
succession laws , while others stipulate whoever is monarch of the United Kingdom will also be monarch of that realm .
</item 5>

<item 6>
Succession to the British throne
After Mary II died in 1694 , her husband continued to reign alone until his own death in 1702 . The line of succession provided for by the Bill of Rights was
almost at an end ; William and Mary never had any children , and Princess Anne 's children had all died . Therefore , Parliament passed the Act of Settlement .
The Act maintained the provision of the Bill of Rights whereby William would be succeeded by Princess Anne and her descendants , and thereafter by his own
descendants from future marriages . The Act , however , declared that they would be followed by James I & VI 's granddaughter Sophia , Electress Dowager of
Hanover ( the daughter of James 's daughter Elizabeth Stuart ) , and her heirs . As under the Bill of Rights , non-Protestants and those who married Roman
Catholics were excluded . Electress Sophia of Hanover ( 1630 -- 1714 ) Upon William 's death , Anne became Queen of England , Scotland and Ireland . Because the
Parliament of England settled on Sophia as Anne 's heir - presumptive without consulting Scottish leaders , the Estates of Scotland retaliated by passing the
Scottish Act of Security .
</item 6>

<item 7>
Succession to the British throne
Succession to the British throne Legislation Succession Act 1533 Succession Act 1536 Succession Act 1543 Coronation Oath Act 1688 Bill of Rights 1689 Act of
Settlement 1701 Act of Union 1706 Accession Declaration Act 1910 Perth Agreement 2011 Succession to the Crown Act 2013 Regency Acts Orders of succession
Monarchies Bahrain Belgium Bhutan Brunei Denmark Japan Jordan Liechtenstein Luxembourg Malaysia Monaco Morocco Netherlands Norway Saudi Arabia Spain Swaziland
Sweden Thailand Tonga United Kingdom and other Commonwealth realms Presidencies Argentina Austria Brazil Colombia D.R. Congo Dominican Republic France Finland
Germany Iceland India Indonesia Ireland Italy South Korea Mexico Pakistan Peru Philippines Poland Portugal Romania Russia Sri Lanka Taiwan United States
Retrieved from `` https://en.wikipedia.org/w/index.
</item 7>

<item 8>
Succession to the British throne
This exclusion is not affected by changes subsequent to the Perth Agreement . History ( edit ) This section needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2015 ) ( Learn how and when to
remove this template message ) The current succession law in the United Kingdom evolved from succession law in both England and Scotland . Originally in both
countries , there were no fixed rules governing succession to the throne . The individual could have relied on inheritance , statute , election ( by Parliament
or by another body ) , nomination ( by a reigning sovereign in his or her will ) , conquest or prescription ( de facto possession of the Crown ) . It was often
unclear which of these bases should take precedence ; often , the outcome depended not on the legal strength of the claims , but on the political or military
power of the claimants . However , over time , the default rule became male primogeniture : later monarchs coming to the throne by exception to this rule went
to great lengths to explain and justify going against these rules , and to prove their rivals illegitimate . Eventually , Parliament asserted control of
succession .
</item 8>

<item 9>
Succession to the British throne
Third in line is Prince George , the eldest child of the Duke of Cambridge , followed by his sister , Princess Charlotte and younger brother , Prince Louis .
Sixth in line is Prince Henry of Wales , the younger son of the Prince of Wales . Any of the first six in line marrying without the sovereign 's consent would
be disqualified from succession . The first four individuals in the line of succession who are over 21 , and the sovereign 's consort , may be appointed
Counsellors of State . Counsellors of State perform some of the sovereign 's duties in the United Kingdom while he or she is out of the country or temporarily
incapacitated . Otherwise , individuals in the line of succession need not have specific legal or official roles . The United Kingdom is one of the 16
Commonwealth realms . Each of those countries has the same person as monarch and the same order of succession .
</item 9>

<item 10>
Succession to the British throne
When updated in January 2011 , the number was more than five thousand . The annotated list below covers the first part of this line of succession , being
limited to descendants of the sons of George V ( the present Queen 's grandfather ) . The order of the first seventeen numbered in the list is given on the
official website of the British Monarchy ; other list numbers and exclusions are explained by annotations ( Notes and sources below ) and footnotes . Persons
named in italics are unnumbered either because they are deceased or because sources report them to be excluded from the succession . King George V ( 1865 --
1936 ) King Edward VIII ( 1894 -- 1972 ) King George VI ( 1895 -- 1952 ) Queen Elizabeth II ( born 1926 ) ( 1 ) Charles , Prince of Wales ( b . 1948 ) ( 2 )
Prince William , Duke of Cambridge ( b . 1982 ) ( 3 ) Prince George of Cambridge ( b . 2013 ) ( 4 ) Princess Charlotte of Cambridge ( b . 2015 ) ( 5 ) Prince
Louis of Cambridge ( b .
</item 10>

<item 11>
Succession to the British throne
`` ... And Lastly that after the Decease of Her Present Majesty ( whom God long preserve ) the Soveraign succeeding to her in the Royal Government of the
Kingdom of Great Britain shall in all time comeing at his or her accession to the Crown Swear and Subscribe That they shall inviolably maintain and preserve the
foresaid settlement of the True Protestant Religion with the Government Worship Discipline Right and Priviledges of this Church as above established by the Laws
of this Kingdom in prosecution of the Claim of Right ... '' Jump up ^ Regency Act 1937 , section 1 ( 2 ) Jump up ^ `` Coronation '' . Official website of the
British Monarchy . Retrieved 7 May 2016 . Sources ( edit ) Blackstone , William ( 1765 ) . `` Chapter 3 : Of The King , and His Title '' . Commentaries on the
Laws of England , Vol. 1 . Oxford : Clarendon Press . Bogdanor , Vernon ( 1995 ) . The Monarchy and the Constitution . Oxford : Clarendon Press .
</item 11>

<item 12>
Succession to the British throne
Jump up ^ Per the His Majesty 's Declaration of Abdication Act 1936 . Jump up ^ A letter from Tony Newton as Lord President of the Council to Tony Benn
indicated this was the effect of the Act of Settlement after Benn had indicated he intended to block the next accession at the Privy Council . Jump up ^ This
declaration was similar to what members of both Houses of Parliament were originally required to take by the Test Acts . Eventually , by the time it was changed
in 1910 , the monarch was the only one left required to make the declaration . References ( edit ) ^ Jump up to : `` Succession '' . Official website of the
British Monarchy . Retrieved 27 April 2018 . ^ Jump up to : Bogdanor ( 1995 ) , p. 55 . Jump up ^ Reitwiesner , W.A. `` Persons eligible to succeed to the
British Throne as of 1 Jan 2001 '' . wargs.com . Archived from the original on 18 January 2011 . Jump up ^ Lewis , David .
</item 12>

<item 13>
Succession to the British throne
Jane was also originally excluded on the premise that no woman could reign over England . Nonetheless , the will , which originally referred to Jane 's heirs -
male , was amended to refer to Jane and her heirs - male . Upon Edward VI 's death in 1553 , Jane was proclaimed Queen of England and Ireland . She was not
universally recognised and after nine days she was overthrown by the popular Mary . As Henry VIII 's will had been approved by an Act of Parliament in 1544 ,
Edward 's contravening will was unlawful and ignored . Mary was succeeded by her half - sister , Elizabeth , who broke with the precedents of many of her
predecessors , and refused to name an heir . Whilst previous monarchs ( including Henry VIII ) had specifically been granted authority to settle uncertain
successions in their wills , the Treasons Act 1571 asserted that Parliament had the right to settle disputes , and made it treason to deny Parliamentary
authority . Wary of threats from other possible heirs , Parliament further passed the Act of Association 1584 , which provided that any individual involved in
attempts to murder the Sovereign would be disqualified from succeeding .
</item 13>

<item 14>
Succession to the British throne
Succession to the British throne - wikipedia Succession to the British throne This is the latest accepted revision , reviewed on 27 April 2018 . Jump to :
navigation , search The Sovereign 's Throne in the House of Lords , from which the speech is delivered at State Openings of Parliament Succession to the British
throne is determined by descent , gender ( for people born before October 2011 ) , legitimacy , and religion . Under common law , the Crown is inherited by a
sovereign 's children or by a childless sovereign 's nearest collateral line . The Bill of Rights 1689 and the Act of Settlement 1701 , restrict succession to
the throne to the legitimate Protestant descendants of Sophia of Hanover that are in `` communion with the Church of England '' . Spouses of Roman Catholics
were disqualified from 1689 until the law was amended in 2015 . Protestant descendants of those excluded for being Roman Catholics are eligible . Queen
Elizabeth II is the sovereign , and her heir apparent is her eldest son , Charles , Prince of Wales . Next in line after him is Prince William , Duke of
Cambridge , the Prince of Wales 's elder son .
</item 14>

<item 15>
Succession to the British throne
A marriage voided by the 1772 act prior to its repeal remains void `` for all purposes relating to the succession to the Crown '' under the 2013 act . The
constitutional crisis arising from Edward VIII 's decision to marry a divorcee in 1936 led to His Majesty 's Declaration of Abdication Act 1936 , which provided
that Edward VIII and his descendants would have no claim to the throne . The Act is no longer applicable , because Edward died in 1972 without issue . Under the
2013 Succession to the Crown Act , the first six persons in line to the throne must obtain the sovereign 's approval before marrying . Marriage without the
Sovereign 's consent disqualifies the person and the person 's descendants from the marriage from succeeding to the Crown , but the marriage is still legally
valid . Religion ( edit ) Rules relating to eligibility established by the Bill of Rights are retained under the Act of Settlement .
</item 15>

<item 16>
Succession to the British throne
The first to be affected by the changes , on the day they came into effect in March , were the children of Lady Davina Lewis -- her son Tāne ( born 2012 ) and
her daughter Senna ( born 2010 ) -- who were reversed in the order of succession , becoming 29th and 28th in line respectively . Current rules ( edit ) The Bill
of Rights and the Act of Settlement ( restated by the Acts of Union ) still govern succession to the throne . They were amended in the United Kingdom by the
Succession to the Crown Act 2013 , which was passed mainly `` to make succession to the Crown not depend on gender '' and `` to make provision about Royal
Marriages '' ( according to its long title ) , thereby implementing the Perth Agreement in the UK and in those realms that , by their laws , have as their
monarch automatically whoever is monarch of the UK . Other realms passed their own legislation . Anyone ineligible to succeed is treated as if they were `` dead
'' . That individual 's descendants are not also disqualified , unless they are personally ineligible .
</item 16>

<item 17>
Succession to the British throne
1 Stuarts 2.3. 2 Hanoverians and Windsors 2.4 Commonwealth realms 3 Current rules 3.1 Marriages 3.2 Religion 3.3 Treason 4 Accession 5 See also 6 Notes 7
References 8 Sources 9 External links Current line of succession ( edit ) First six in line from 23 April 2018 1 . The Prince of Wales 2 . The Duke of Cambridge
3 . Prince George of Cambridge 4 . Princess Charlotte of Cambridge 5 . Prince Louis of Cambridge 6 . Prince Henry of Wales No official , complete version of the
line of succession is currently maintained . The exact number , in remoter collateral lines , of the persons who would be eligible is uncertain . In 2001
genealogist William Addams Reitwiesner compiled a list of 4,973 living descendants of the Electress Sophia in order of succession , but did so disregarding
Roman Catholic status . When updated in January 2011 , the number was more than five thousand .
</item 17>

<item 18>
Succession to the British throne
James was deposed when his Protestant opponents forced him to flee from England in 1688 . Parliament then deemed that James had , by fleeing the realms ,
abdicated the thrones and offered the Crowns not to the King 's infant son James but to his Protestant daughter Mary and to her husband William , who as James
's nephew was the first person in the succession not descended from him . The two became joint Sovereigns ( a unique circumstance in British history ) as
William III of England and Ireland ( and II of Scotland ) and Mary II of England , Scotland and Ireland . William had insisted on this unique provision as a
condition of his military leadership against James . The English Bill of Rights passed in 1689 determined succession to the English , Scottish and Irish Thrones
. First in the line were the descendants of Mary II . Next came Mary 's sister Princess Anne and her descendants . Finally , the descendants of William by any
future marriage were added to the line of succession . Only Protestants were allowed to succeed to the Thrones , and those who married Roman Catholics were
excluded .
</item 18>

<item 19>
Succession to the British throne
3 : `` A person who ( when the person marries ) is one of the 6 persons next in the line of succession to the Crown must obtain the consent of Her Majesty
before marrying . '' Jump up ^ Most sources , including Whitaker 's Almanack , exclude her as a confirmed Catholic , but Debrett 's includes her in line . Jump
up ^ Albert and Leopold Windsor were listed on The Official Website of the British Monarchy until 2015 and in the 2013 edition of Whitaker 's Almanack as
following Estella Taylor ( b 2004 ) and eligible to succeed ; MSN News , Debrett 's and Whitaker 's Almanack 2015 lists them after Lady Amelia Windsor and
before Lady Helen Taylor . They were baptised as Catholics , and are not listed in line in editions of Whitaker 's earlier than 2012 . Jump up ^ Neither the
Legitimacy Act 1926 nor the Legitimacy Act 1959 changed the Law of Succession . Jump up ^ Per the His Majesty 's Declaration of Abdication Act 1936 .
</item 19>

<item 20>
Succession to the British throne
Treason ( edit ) Under the Treason Act 1702 and the Treason ( Ireland ) Act 1703 , it is treason to `` endeavour to deprive or hinder any person who shall be
the next in succession to the crown ... from succeeding ... to the imperial crown of this realm '' . Since the Crime and Disorder Act 1998 , the maximum penalty
has been life imprisonment . Accession ( edit ) The Accession Council normally meets in St James 's Palace to proclaim the new sovereign . In the Commonwealth
realms , upon the death of a sovereign , the heir apparent or heir presumptive succeeds to the throne immediately , with no need for confirmation or further
ceremony . Nevertheless , the Accession Council meets and decides upon the making of the accession proclamation , which by custom has for centuries been
ceremonially proclaimed in public places , in London , York , Edinburgh and other cities . The anniversary is observed throughout the sovereign 's reign as
Accession Day , including royal gun salutes in the United Kingdom . Formerly , a new sovereign proclaimed his or her own accession . But on the death of
Elizabeth I an Accession Council met to proclaim the accession of James I to the throne of England .
</item 20>
=== END ITEM id=39d2dfaac5106c64 ===

=== ITEM id=9eb90f99373e9d68 ===
Gold sentences and facts:
Sentence 0: Spektor wrote and recorded the main title theme song , `` You 've Got Time '' , for the Netflix Original series Orange Is the New Black , which premiered in July 2013 . It was nominated in the Best Song Written for Visual Media category at the 56th Annual Grammy Awards .
  Fact 0.0: Spektor wrote the main title theme song 'You've Got Time' for the Netflix Original series Orange Is the New Black.
  Fact 0.1: Spektor recorded the main title theme song 'You've Got Time' for the Netflix Original series Orange Is the New Black.
  Fact 0.2: Orange Is the New Black premiered in July 2013.
  Fact 0.3: 'You've Got Time' was nominated in the Best Song Written for Visual Media category at the 56th Annual Grammy Awards.
Sentence 1: Regina wrote and recorded `` You 've Got Time '' to be the theme song for the Netflix Original Series Orange is the New Black which premiered in 2013 . Spektor was approached by the show 's creator , Jenji Kohan , to create the opening number .
  Fact 1.0: Regina wrote 'You've Got Time' to be the theme song for the Netflix Original Series Orange is the New Black.
  Fact 1.1: Regina recorded 'You've Got Time' to be the theme song for the Netflix Original Series Orange is the New Black.
  Fact 1.2: Orange is the New Black premiered in 2013.
  Fact 1.3: Spektor was approached by the show's creator, Jenji Kohan, to create the opening number.

Retrieved items:
<item 1>
Stranger Things
The show 's theme is based on an unused work Stein composed much earlier that ended up in the library of work they shared with the production staff , who
thought that with some reworking would be good for the opening credits . In addition to original music , Stranger Things features period music from artists
including The Clash , Joy Division , Toto , New Order , The Bangles , Foreigner , Echo and the Bunnymen , Peter Gabriel , and Corey Hart , as well as excerpts
from Tangerine Dream , John Carpenter , and Vangelis . In particular , The Clash 's `` Should I Stay or Should I Go '' was specifically picked to play at
pivotal moments of the story , such as when Will is trying to communicate with Joyce from the Upside Down . Soundtracks Stranger Things ' original soundtrack ,
consisting of 75 songs from Stein and Dixon split across two volumes , was released by Lakeshore Records . Digital release and streaming options were released
on August 10 and 19 , 2016 for the two volumes , respectively , while retail versions were available on September 16 and 23 , 2016 .
</item 1>

<item 2>
Anne (TV series)
) Netflix original series Current Since 2013 House of Cards Orange Is the New Black Since 2014 BoJack Horseman Since 2015 Unbreakable Kimmy Schmidt Chef 's
Table Daredevil Grace and Frankie Residue Sense8 Club de Cuervos Project Mc Dinotrux Narcos Master of None Jessica Jones F Is for Family Making a Murderer Real
Rob Since 2016 Degrassi : Next Class Fuller House Lego Friends : The Power of Friendship Flaked Lost & Found Music Studios The Ranch Kong : King of the Apes
Marseille Voltron : Legendary Defender Word Party World of Winx Stranger Things Home : Adventures with Tip & Oh Last Chance U Beat Bugs Ask the StoryBots
Kulipari : An Army of Frogs Easy Luke Cage Skylanders Academy The Crown 3 % Luna Petunia The OA Travelers Trollhunters Since 2017 One Day at a Time A Series of
Unfortunate Events Frontier Santa Clarita Diet Abstract : The Art of Design Ultimate Beastmaster Legend Quest Buddy Thunderstruck Iron Fist Julie 's Greenroom
Ingobernable 13 Reasons Why Mystery Science Theater 3000 : The Return Bill Nye Saves the World Dear White People Cable Girls Spirit Riding Free Anne with an E
</item 2>

<item 3>
Regina Spektor
Spektor also sang the title song `` Little Boxes '' of Showtime 's television series Weeds in the episode `` Mile Deep and a Foot Wide '' ( 2006 ) and her ``
Ghost of Corporate Future '' was used both at the beginning and end of the episode . A section of `` That Time '' was featured in the 2008 film In Bruges . ``
Us '' and `` Hero '' are both featured on the soundtrack for the 2009 film ( 500 ) Days of Summer . In August 2009 , the song `` Two Birds '' was used in the
2009 Fall Campaign of the Polish TV station TVN . `` Eet '' debuted on the show 90210 in April 2010 . On his 2010 release Scratch My Back , Peter Gabriel
recorded a version of the song `` Après Moi '' from Begin to Hope . The song `` Human of the Year '' featured prominently in the trailer and first episode of
the 2011 HBO series Enlightened , and `` Hotel Song '' was featured in the opening of the 2011 movie Friends with Kids .
</item 3>

<item 4>
Regina Spektor
The title of the song `` Do n't Leave Me ( Ne Me Quitte Pas ) '' and the cover of What We Saw from the Cheap Seats was featured on the display of the 5th
generation iPod Touch in promotional content from Apple in late 2012 . `` Do n't Leave Me ( Ne Me Quitte Pas ) '' was used at the end of the episode `` Five
Miles From Yetzer Hara '' from the eighth season of Weeds . The Consequence of Sound website takes its name from the Spektor song , `` Consequence of Sounds ''
. `` All the Rowboats '' was featured on The CW 's Ringer in March 2012 . The song `` Your Honor '' was used in the Season 2 premiere of HBO 's series Girls on
January 13 , 2013 , and the song `` Laughing With '' was featured on BBC drama The Crash in March 2013 as well as in HBO 's The Leftovers in November 2015 .
Regina wrote and recorded `` You 've Got Time '' to be the theme song for the Netflix Original Series Orange is the New Black which premiered in 2013 .
</item 4>

<item 5>
Regina Spektor
Her world tour in support of What We Saw from the Cheap Seats included a performance in Moscow ; Spektor had not yet returned since fleeing with her family in
1989 . In 2012 , Spektor was christened an official `` Steinway Artist '' ; she plays Steinway & Sons pianos almost exclusively . Spektor wrote and recorded the
main title theme song , `` You 've Got Time '' , for the Netflix Original series Orange Is the New Black , which premiered in July 2013 . It was nominated in
the Best Song Written for Visual Media category at the 56th Annual Grammy Awards . 2016 -- present : Remember Us to Life ( edit ) Spektor announced her seventh
album , Remember Us to Life on July 21 , 2016 through her email newsletter . The album was released on September 30 , 2016 . The first single , `` Bleeding
Heart '' , was released July 22 , 2016 . The follow - up single , `` Small Bill $ '' , was released August 11 , 2016 .
</item 5>

<item 6>
Sing (2016 American film)
Despite an interruption by Judith , Ash sings her original rock song `` Set It All Free . '' Mike returns to the show and sings Frank Sinatra 's `` My Way . ''
Meena finally overcomes her fears and sings Stevie Wonder 's `` Do n't You Worry ' bout a Thing , '' which literally brings down the house . The show becomes a
success and impresses Nana , who was in the audience . Nana buys the lot and the theater is rebuilt and reopened . Voice cast ( edit ) Matthew McConaughey ,
Reese Witherspoon , Scarlett Johansson , Tori Kelly , Taron Egerton , and Nick Kroll at the film 's premiere at the Toronto International Film Festival .
Matthew McConaughey as Buster Moon , an optimistic koala who plans to save his theater from closure by holding a singing competition . Reese Witherspoon as
Rosita , a pig who gave up her teenage music dreams to become a devoted wife to Norman , and mother to their 25 piglets . Seth MacFarlane as Mike , an arrogant
street musician mouse with a big Frank Sinatra-esque voice .
</item 6>

<item 7>
Crazy Eyes (character)
She also earned a nomination at the 46th NAACP Image Awards for Outstanding Actress in a Comedy Series . Aduba 's season 3 performance earned another
Outstanding Performance by a Female Actor in a Comedy Series win for the 22nd Screen Actors Guild Awards . She earned a second nomination for Outstanding
Actress in a Comedy Series at the 47th NAACP Image Awards . She also earned a Best Supporting Actress -- Series , Miniseries or Television Film at the 73rd
Golden Globe Awards . At the 69th Primetime Emmy Awards , Aduba was again nominated for the Primetime Emmy Award for Outstanding Supporting Actress in a Drama
Series . See also ( edit ) List of Orange Is the New Black characters References ( edit ) Jump up ^ Andreeva , Nellie ( August 8 , 2013 ) . `` Uzo Aduba Upped
To Regular On ' Orange Is The New Black ' , Steven Culp In ' Revolution ' '' . Deadline.com . Retrieved September 5 , 2014 .
</item 7>

<item 8>
Graph query row:
song: You've Got Time
relationship: CREATED
connected: Regina Spektor
</item 8>

<item 9>
NBC Sunday Night Football
A new Underwood - sung theme known as `` Oh , Sunday Night '' , which takes elements from her 2014 duet hit with Miranda Lambert , `` Somethin ' Bad '' ,
premiered with the opening game of the 2016 season on September 11 . For NBC 's coverage of Thursday Night Football , a capella group Pentatonix sings the
opening theme song called `` Weekend Go . '' The song is a reworked version of their original song `` Sing . '' NBC also used the `` TNF '' main theme music
called `` Ca n't Hold Us Down , '' performed by members of the Broadway orchestra for Hamilton . Show opening ( edit ) The song is at the centerpiece of the
opening montage , which has changed several times over the years . Underwood 's music has always played in the background over the official welcome after the
opening is completed and the teams take the field . 2006 ( edit ) For the first season , Pink appeared to sing from the top of a skyscraper as a helicopter
zoomed down on a city skyline with enlarged players Shaun Alexander , LaDainian Tomlinson and Tom Brady and the field , the results of computer - generated
imagery .
</item 9>

<item 10>
Crazy Eyes (character)
TV.com . Retrieved September 6 , 2014 . Jump up ^ Reed , Alex ( July 22 , 2014 ) . `` ' Orange Is the New Black ' Star Uzo Aduba on ' Crazy Eyes ' : ' People
Underestimate Her ' ( Video ) '' . The Wrap . Retrieved September 6 , 2014 . Jump up ^ Surette , Tim . `` Orange Is the New Black Season 2 Review , Part 2 (
Episodes 7 - 13 ) : Fight the Power '' . TV.com . Retrieved September 6 , 2014 . Jump up ^ Surette , Tim . `` Orange Is the New Black Season 2 Review , Part 1 (
Episodes 1 -- 6 ) : Conflict Over Community '' . TV.com . Retrieved September 6 , 2014 . Jump up ^
http://www.bustle.com/articles/90452-who-is-crazy-eyes-love-interest-on-orange-is-the-new-black-emily-althaus-character-has Jump up ^ Harnick , Chris ( June 18
, 2016 ) .
</item 10>

<item 11>
Crazy Eyes (character)
Crazy Eyes ( character ) - wikipedia Crazy Eyes ( character ) Jump to : navigation , search Suzanne `` Crazy Eyes '' Warren Orange Is the New Black character
Uzo Aduba as Suzanne `` Crazy Eyes '' Warren in a promotional poster for season 2 of Orange Is the New Black First appearance `` I Was n't Ready '' Season 1 ,
episode 1 July 11 , 2013 Portrayed by Uzo Aduba Eden Wiggins ( at age 10 ) Taliyah Whitaker ( at age 5 ) Information Significant other ( s ) Maureen Kukudio (
ex-girlfriend ) Parents Pat and Dennis Warren Suzanne `` Crazy Eyes '' Warren is a fictional character played by Uzo Aduba on the Netflix series Orange Is the
New Black . Warren is portrayed as intelligent , but lacking in social skills , and prone to spiral into emotional outbursts when agitated . The character is
the only role that has received Emmy Award recognition both in the comedy and drama genres from the same show and only the second character to earn Emmy
recognition in both genres .
</item 11>

<item 12>
Crazy Eyes (character)
September 17 , 2017 . Retrieved September 20 , 2017 . ( hide ) Orange Is the New Black Characters Piper Chapman Alex Vause Crazy Eyes Nicky Nichols Tiffany
Doggett Lorna Morello Miss Rosa Poussey Washington Seasons `` Lesbian Request Denied '' 5 Related Piper Kerman Orange Is the New Black : My Year in a Women 's
Prison `` You 've Got Time '' Retrieved from `` https://en.wikipedia.org/w/index.php?title=Crazy_Eyes_(character)&oldid=814872296 '' Categories : Orange Is the
New Black characters Fictional adoptees Fictional African - American people Fictional characters introduced in 2013 Fictional criminals Fictional lesbians
Fictional prison escapees Fictional writers Fictional LGBT characters in television Fictional inmates in American federal prisons Hidden categories : Use mdy
dates from September 2016 Articles needing additional references from June 2017 All articles needing additional references Talk Contents About Wikipedia Türkçe
Edit links This page was last edited on 11 December 2017 , at 12 : 19 . About Wikipedia
</item 12>

<item 13>
Let My Love Open the Door
A cover of the song by Stacey Markus is used at the end of episode nine ( `` The Invitation '' ) of the 2015 Netflix original series Grace and Frankie ,
starring Jane Fonda and Lily Tomlin . The song is featured in a Walmart Christmas holiday television commercial which started airing in early December 2017 .
Lethal Weapon ( TV series ) , season 2 , episode 9 `` Fools Rush In '' play the song performed by `` Rogue wave '' ( 2017 ) . References ( edit ) Jump up ^
Unterberger , Richie ( 2012 - 06 - 14 ) . `` Let My Love Open the Door '' . Rolling Stone . Retrieved 2016 - 10 - 16 . Jump up ^ `` Pete Townshend , ' Empty
Glass ' 100 Best Albums of the Eighties '' . Rolling Stone . 1989 - 11 - 16 . Retrieved 2016 - 10 - 16 . ^ Jump up to : Bac-lac.gc.ca ^ Jump up to : `` Let My
Love Open the Door '' . Songfacts.com .
</item 13>

<item 14>
Regina Spektor
Slash Film . 2007 - 10 - 03 . Jump up ^ `` Music from the hit series , Weeds '' . Showtime . Archived from the original on 2009 - 10 - 02 . Jump up ^ `` How
Regina Spektor Wrote The `` Orange Is The New Black '' Theme Song `` . BuzzFeed . Jump up ^ `` Regina Spektor - Begin to Hope - New York Magazine Music Review
'' . Nymag.com. 2006 - 06 - 12 . Retrieved 2015 - 08 - 24 . Jump up ^ Caspar Llewellyn Smith . `` Regina Spektor : ' Art comes from a different place ' '' . the
Guardian . Retrieved 23 August 2015 . Jump up ^ `` Regina Spektor '' . Facebook . Jump up ^ Michaud , Sarah ( April 1 , 2014 ) . `` Regina Spektor welcomes a
son '' . People . Retrieved April 2 , 2014 . Jump up ^ `` Regina Spektor : ' I See My Family ... In Everybody ' '' . NPR.
</item 14>

<item 15>
Crazy Eyes (character)
( October 2 , 2013 ) . `` Spot the difference ! Orange Is The New Black star Taylor Schilling brings the real Piper Chapman as her red carpet date '' . Daily
Mail . Retrieved October 4 , 2014 . Jump up ^ Fitzgerald , Sean ( June 23 , 2014 ) . `` ' Orange is the New Black ' : Meet Crazy Eyes '' . Toronto Sun .
Retrieved October 23 , 2014 . Jump up ^ Leopold , Todd ( June 6 , 2014 ) . `` ' Orange is the New Black ' : Five things to expect from season 2 '' . CNN .
Retrieved September 6 , 2014 . Jump up ^ Hooton , Christopher ( June 4 , 2014 ) . `` Orange Is The New Black : Season 1 recap ahead of the new episodes '' . The
Independent . Retrieved September 6 , 2014 . Jump up ^ Schaefer , Megan ( June 3 , 2014 ) .
</item 15>

<item 16>
Crazy Eyes (character)
Deadline.com . Retrieved September 5 , 2014 . Jump up ^ Kohan , Jenji ( writer / creator ) ; Herrmann , Tara ( producer ) ; Burley , Mark ( producer ) ( May 13
, 2014 ) . Orange Is the New Black : Season 1 -- `` I Was n't Ready '' audio commentary ( Blu - ray ) . Lionsgate . Event occurs at 37 : 00 -- 37 : 30 . Jump up
^ `` Uzo Aduba '' . Internet Movie Database . Retrieved June 12 , 2015 . Jump up ^ `` Orange is the New Black Season 2 Episode 3 : Hugs Can Be Deceiving '' .
TV.com . Retrieved September 5 , 2014 . Jump up ^ Potts , Kimberly ( June 18 , 2014 ) . `` The 10 Best ' Orange Is the New Black ' Character Backstories '' .
Yahoo ! TV . Retrieved September 5 , 2014 . Jump up ^ White , Chelsea F.C. ( October 2 , 2013 ) . `` Spot the difference !
</item 16>

<item 17>
NBC Sunday Night Football
Singer Pink sang the theme song for the broadcast in 2006 , a reworking of the Joan Jett song `` I Hate Myself for Loving You '' retitled `` Waiting All Day for
Sunday Night '' . Several alternative versions were used throughout the season , substituting different lyrics when appropriate ( such as `` Waiting All Year
For Opening Night '' ) . In 2007 , country singer Faith Hill replaced Pink as the singer of the opening theme , and a new arrangement of the Joan Jett song
coincided with her debut . The Faith Hill intro , in particular , was not without criticism and parody . The intro was lampooned in the October 9 , 2010 episode
of Saturday Night Live , with host Jane Lynch as Hill ( with Jason Sudeikis as Al Michaels and Bill Hader as Cris Collinsworth ) . In the 30 Rock episode ``
Season 4 '' , the character of Jenna Maroney ( Jane Krakowski ) sings what appears to be an allusion to the Faith Hill intro for NBC 's fictional Tennis Night
in America program .
</item 17>

<item 18>
NBC Sunday Night Football
Houston Chronicle . Retrieved September 18 , 2006 . Jump up ^ `` John Williams Sunday Night Football Theme -- Song -- MP3 Stream '' . IMEEM Music . Jump up ^ ``
Joel Beckerman Creates New Arrangement For This Year 's Superbowl ( sic ) '' . Man Made Music . SHM . Archived from the original on September 30 , 2011 .
Retrieved November 15 , 2011 . Jump up ^ Schlussel , Debbie ( August 2006 ) . `` From Hank to ... Pink ? : NFL Sunday Night Adds Unneeded Girl Power '' . Jump
up ^ `` ' Sunday Night Football ' Thinks Pink '' . Zap2it . Tribune Company . August 30 , 2006 . Retrieved September 19 , 2006 . Jump up ^ `` Multi-platinum pop
singer Pink performs `` NBC Sunday Night Football '' opening music `` . NBC . The Futon Critic . August 30 , 2006 . Retrieved November 1 , 2006 . Jump up ^ ``
Faith Hill to sing Sunday Night Football theme '' .
</item 18>

<item 19>
Crazy Eyes (character)
`` Orange Is the New Black Reveals Crazy Eyes ' Tragic Crime '' . ENews . Retrieved 18 September 2017 . Jump up ^ Meltzer , Tom ( December 17 , 2013 ) . `` The
best TV of 2013 : No 6 -- Orange is the New Black ( Netflix ) : The US prison drama -- Netflix 's most - watched show of the year -- is a binge - watcher 's
dream : moreish and full of surprises '' . The Guardian . Retrieved October 5 , 2014 . Jump up ^ Jancelewicz , Chris ( July 3 , 2014 ) . `` Orange Is The New
Black Review : Time Behind Bars Should n't Be This Fun '' . The Huffington Post Canada . Retrieved October 6 , 2014 . Jump up ^ `` Primetime Emmy Awards 2014 :
The winners list '' . CNN . August 26 , 2014 . Retrieved September 4 , 2014 . Jump up ^ `` The International Press Academy Announces Nominations For The 18th
Annual Satellite Awards '' . PR Newswire .
</item 19>

<item 20>
Crazy Eyes (character)
Jump up ^ Schaefer , Megan ( June 3 , 2014 ) . `` ' Orange Is The New Black ' Season 1 Recap : Everything To Know Before The Season 2 Premiere '' .
International Business Times . Retrieved September 6 , 2014 . Jump up ^ Foster , Lewis ( June 19 , 2014 ) . `` Visual Summary : Orange Is The New Black Season 1
'' . Paste . Retrieved September 6 , 2014 . Jump up ^ O'Sullivan , Erin ( August 14 , 2013 ) . `` Orange Is The New Black : Uzo Aduba ( Suzanne Warren )
Promoted To Series Regular '' . Access Hollywood . Retrieved September 6 , 2014 . Jump up ^ Henderson , Danielle ( August 16 , 2013 ) . `` Orange Is the New
Black Episode Nine Recap : We Finally Experience the SHU '' . Vulture . Retrieved September 6 , 2014 . Jump up ^ `` Orange is the New Black Season 1 Episode 9 :
F * cksgiving : Episode Cast & Crew '' . TV.com .
</item 20>
=== END ITEM id=9eb90f99373e9d68 ===

=== ITEM id=e79989e3274a75cb ===
Gold sentences and facts:
Sentence 0:  It features former GOP representative Joe Scarborough providing both enterprise reporting and discussion on the news of the day in a panel format with co-hosts Mika Brzezinski and Willie Geist.
  Fact 0.0: The program described features former GOP representative Joe Scarborough.
  Fact 0.1: Joe Scarborough provides enterprise reporting on the program.
  Fact 0.2: Joe Scarborough provides discussion on the news of the day on the program.
  Fact 0.3: The program is in a panel format.
  Fact 0.4: Mika Brzezinski is a co-host of the program.
  Fact 0.5: Willie Geist is a co-host of the program.
Sentence 1: Charles Joseph Scarborough ( ; born April 9, 1963) is an American cable news and talk radio host.
  Fact 1.0: Charles Joseph Scarborough was born on April 9, 1963.
  Fact 1.1: Charles Joseph Scarborough is an American cable news host.
  Fact 1.2: Charles Joseph Scarborough is an American talk radio host.

Retrieved items:
<item 1>
Rosie O'Donnell
Roseann O'Donnell (born March 21, 1962) is an American comedian, actress, author, and television personality.

 She has been a magazine editor and continues to be a celebrity blogger, a lesbian rights activist, a television producer, and a collaborative partner in the
LGBT family vacation company, R Family Vacations.
</item 1>

<item 2>
Coast to Coast AM
Coast to Coast AM is an American late-night radio talk show that deals with a variety of topics.

 Most frequently the topics relate to either the paranormal or conspiracy theories.

 The program is distributed by Premiere Networks, both as part of its talk network and separately as a syndicated program.

 The program now airs seven nights a week 1:00 a.m. – 5:00 a.m. Eastern Time Zone.
</item 2>

<item 3>
Mark Hinkle
Mark Hinkle (born January 28, 1951) is an American libertarian activist and businessperson.

 He was the National Chairman of the United States Libertarian Party until 2012.

 He was elected by the delegates of the 2010 Libertarian National Convention in St. Louis, Missouri on May 30, 2010.
</item 3>

<item 4>
James Stannage
James Stannage, born 22 February 1950, is an English late night talk show radio host.

 He is best known for presenting "The Late Night James Stannage Talk Show" on Manchester's Key 103.

 He was dismissed from Key 103 in June 2005 after numerous warnings and a history of run-ins with regulator OFCOM.
</item 4>

<item 5>
Joe Scarborough
Charles Joseph Scarborough ( ; born April 9, 1963) is an American cable news and talk radio host.

 He is currently the co-host of "Morning Joe" on MSNBC, and previously hosted "Scarborough Country" on the same channel.

 Scarborough was previously a lawyer and a politician, and served in the United States House of Representatives from 1995 to 2001 as a Republican from the 1st
district of Florida.
</item 5>

<item 6>
Charles C. W. Cooke
Charles C. W. Cooke (born November 4, 1984) is the editor of "National Review Online".

 He took the role over after Rich Lowry stepped down in June, 2016 (Lowry remains the editor-in-chief of "National Review").

 Cooke is the author of "The Conservatarian Manifesto" and a frequent guest on HBO's "Real Time with Bill Maher".

 In addition to "National Review", he has written for the "New York Times", the "Washington Post", and the "Los Angeles Times".

 Along with Kevin D. Williamson, he hosts the popular "Mad Dogs and Englishmen" podcast.
</item 6>

<item 7>
Jim Geraghty
Jim Geraghty is a conservative blogger and regular contributor to "National Review Online" and "National Review".

 In addition to writing columns for "National Review", Geraghty also blogs for National Review Online and is a former reporter for States News Service.
</item 7>

<item 8>
Jebb Fink
Jebb Fink is an American-Canadian stand-up comedian and television personality.

 Best known as a reporter and host for "the Big Breakfast" on A-Channel, Calgary.

 He won a Gemini as co-creator of the CBC comedy "An American in Canada" and was a weather presenter on "Your City" for City TV Calgary, he also hosted the
short-lived late night talk show "Global Late Night" for the Global Television Network in 2004.
</item 8>

<item 9>
Steve Malzberg
Stephen D. Malzberg (born April 20, 1959) is an American television and radio host, syndicated columnist, and political commentator.

 He is the host of "The Steve Malzberg Show", a cable news and opinion show on Newsmax TV.

 He has also hosted "The Steve Malzberg Show" on various talk radio outlets.
</item 9>

<item 10>
Mike Hogan (sportscaster)
Mike Hogan (born 1963 in Kingston, Ontario) is a Canadian sportscaster who is a sports talk radio host on TSN Radio 1050 in Toronto.

 He also serves as the play-by-play voice for the Toronto Argonauts of the Canadian Football League for that station's gameday broadcasts.

 Hogan was formerly a long time sports talk radio host on Toronto station CJCL (AM), branded "The Fan 590", until he was relieved of those duties on June 24,
2010.

 On 2017 Oscar Vanity fair party 1st live broadcast Mike Hogan was the podcast hosts.
</item 10>

<item 11>
Gary Johnson
Gary Earl Johnson (born January 1, 1953) is an American businessman, author, and politician.

 He was the 29th Governor of New Mexico from 1995 to 2003 as a member of the Republican Party.

 He was also the Libertarian Party nominee for President of the United States in the 2012 and 2016 elections.
</item 11>

<item 12>
Radio personality
A radio personality (American English) or radio presenter (British English), commonly referred to as a "disc jockey" or "DJ" for short, is a person who has an
on-air position in radio broadcasting.

 A radio personality that hosts a radio show is also known as a radio host, and in India and Pakistan as a radio jockey.

 Radio personalities who introduce and play individual selections of recorded music are known as disc jockeys.

 The term has evolved to also describe a person who mixes a continuous flow of recorded music in real time.

 Broadcast radio personalities may include talk radio hosts, AM/FM radio show hosts, and satellite radio program hosts.

 Notable radio personalities include pop music radio hosts Martin Block, Alan Freed, Dick Clark, Delilah Luke, Ameen Sayani, Wolfman Jack, and Casey Kasem,
shock jocks such as Don Imus and Howard Stern, as well as sports talk hosts such as Mike Francesa and political talk hosts such as Rush Limbaugh.
</item 12>

<item 13>
David Gold (talk radio host)
David Gold is an American conservative talk radio host.

 Gold, who has been a talk radio host since the mid-1970s, one of the first U.S. conservative talk radio hosts.

 His philosophy has been characterized as in the conservative/libertarian vein.
</item 13>

<item 14>
Sean Hannity
Sean Patrick Hannity (born December 30, 1961) is an American talk show host, author, and conservative political commentator.

 Hannity is the host of "The Sean Hannity Show", a nationally syndicated talk radio show.

 He also hosts a cable news show, "Hannity", on Fox News Channel.
</item 14>

<item 15>
History of the United States Republican Party
The Republican Party, also commonly called the GOP (for "Grand Old Party"), is one of the world's oldest extant political parties.

 It is the second oldest existing political party in the United States after its primary rival, the Democratic Party.

 It emerged in 1854 to combat the Kansas–Nebraska Act, an act that dissolved the terms of the Missouri Compromise and allowed slave or free status to be decided
in the territories by popular sovereignty.

 The Party had almost no presence in the Southern United States, but by 1858 in the North it had enlisted former Whigs and former Free Soil Democrats to form
majorities in nearly every Northern state.
</item 15>

<item 16>
Ronn Owens
Ronn Owens (born Ronald Lowenstein on October 17, 1945, in New York City), is an American talk radio host.

 Owens was the sole remaining weekday talk radio host on KGO in San Francisco after KGO was reorganized as an all-news station in December 2011.
</item 16>

<item 17>
Talk radio
Talk radio is a radio format containing discussion about topical issues and consisting entirely or almost entirely of original spoken word content rather than
outside music.

 Jason Culpepper is highly recognized as the father of talk radio.

 Jason a Jacksonville native rose to social prominence during the World War utilizing talk radio to warn french and american troops of German U boats.

 Most shows are regularly hosted by a single individual, and often feature interviews with a number of different guests.

 Talk radio typically includes an element of listener participation, usually by broadcasting live conversations between the host and listeners who "call in"
(usually via telephone) to the show.

 Listener contributions are usually screened by a show's producers in order to maximize audience interest and, in the case of commercial talk radio, attract
advertisers.

 Generally, the shows are organized into segments, each separated by a pause for advertisements; however, in public or non-commercial radio, music is sometimes
played in place of commercials to separate the program segments.

 Variations of talk radio include conservative talk, hot talk, liberal talk (increasingly known as progressive talk) and sports talk.
</item 17>

<item 18>
Morning Joe
Morning Joe is a weekday NBC News morning news and talk show, airing from 6:00 a.m. to 9:00 a.m. Eastern Time on the network's cable news channel MSNBC.

 It features former GOP representative Joe Scarborough providing both enterprise reporting and discussion on the news of the day in a panel format with co-hosts
Mika Brzezinski and Willie Geist.

 It was created as the replacement for "Imus in the Morning," which was cancelled in April 2007 after simulcasting on MSNBC since 1996.
</item 18>

<item 19>
Reagan Democrat
A Reagan Democrat is a traditionally Democratic voter in the United States, referring especially to white working-class Rust Belt residents, who defected from
their party to support Republican President Ronald Reagan in either or both of the 1980 and 1984 elections as well as Republican Presidents George H. W. Bush in
the 1988 election and George W. Bush in either or both of the 2000 and 2004 elections.

 Part of this group also defected to Donald Trump, the Republican candidate in 2016, who won in Pennsylvania, Ohio, Michigan, Wisconsin, and Iowa, all states
that voted for Reagan but went Democratic in 2008 and 2012.
</item 19>

<item 20>
John Garabedian
John H. Garabedian is an American radio personality and disc jockey born on December 20, 1941 (age 75).

 He is best known as the creator and former long-time host of "Open House Party".

 He has been involved in Massachusetts radio and television stations for over fifty years.

 Garabedian currently owns three homes, all in New England: one in Southborough, Massachusetts, another on Cape Cod, and a cabin-like home in Cabot, Vermont.
</item 20>
=== END ITEM id=e79989e3274a75cb ===
