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

=== ITEM id=c3a8fc99bbf825a6 ===
Gold sentences and facts:
Sentence 0:  One of only three writers to win the Pulitzer Prize for Fiction more than once (the others were Booth Tarkington and William Faulkner), Updike published more than twenty novels, more than a dozen short-story collections, as well as poetry, art and literary criticism and children's books during his career.
  Fact 0.0: Updike was one of only three writers to win the Pulitzer Prize for Fiction more than once.
  Fact 0.1: The other two writers who won the Pulitzer Prize for Fiction more than once were Booth Tarkington and William Faulkner.
  Fact 0.2: Updike published more than twenty novels during his career.
  Fact 0.3: Updike published more than a dozen short-story collections during his career.
  Fact 0.4: Updike published poetry during his career.
  Fact 0.5: Updike published art and literary criticism during his career.
  Fact 0.6: Updike published children's books during his career.
Sentence 1:  Seventeen of his novels were bestsellers, and more than 100 million copies of his books are in print.
  Fact 1.0: Seventeen of Updike's novels were bestsellers.
  Fact 1.1: More than 100 million copies of Updike's books are in print.

Retrieved items:
<item 1>
Tom Clancy's Net Force Explorers: Gameprey
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 1>

<item 2>
Doublecross (series)
The 39 Clues: Doublecross is the fourth series in the 39 Clues series of books.

 It follows the story of the Cahills as they suffer from infighting.

 In the first book, Mission Titanic, Ian Kabra has become the new leader of the Cahills.

 Dan and Amy decided to take a break from the Cahills after nearly dying from combating Pierce and his thugs.

 Although Ian believe that he is much more fit to rule the Cahills that Amy and Dan, it seems that the Cahills do not fully recognize Ian as the leader.

 Ian has suspicions that many Cahills are plotting a coup.

 When this coup is realized, Ian Kabra and Cara Pierce are expelled from the Cahill home in Attleboro, Massachusetts.

 The leader of the coup is the Outcast, and he plans to replicate history's worst disasters in order to test Cahill leadership.

 The Cahills are expected to prevent the disasters in order to prove that they are worthy.

 Throughout the series, the Cahills make many shocking discoveries, discovering that Grace was actually ruthless and cruel, and that the Outcast is Nathaniel
Hartford, the husband of Grace whom Grace wanted dead.

 There are four books in the series:
</item 2>

<item 3>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 3>

<item 4>
Orson Scott Card
Orson Scott Card (born August 24, 1951) is an American novelist, critic, public speaker, essayist, and columnist.

 He writes in several genres but is known best for science fiction.

 His novel "Ender's Game" (1985) and its sequel "Speaker for the Dead" (1986) both won Hugo and Nebula Awards, making Card the only author to win both science
fiction's top U.S. prizes in consecutive years.

 A feature film adaptation of "Ender's Game", which Card co-produced, was released in late October 2013 in Europe and on November 1, 2013, in North America.
</item 4>

<item 5>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 5>

<item 6>
Tom Clancy's Net Force Explorers: High Wire
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 6>

<item 7>
Tom Clancy's Rainbow 6: Patriots
Tom Clancy's Rainbow 6: Patriots is a cancelled first-person shooter video game, part of the "Tom Clancy's Rainbow Six" series, announced on the cover of the
December 2011 issue of "Game Informer".

 It was to be published by Ubisoft, and was developed by the company's Montreal studio, with additional development by Ubisoft Toronto and Red Storm
Entertainment.

 Due to the death of Tom Clancy in October 2013, concern was raised that this game would become the last to bear his name.

 Ubisoft has since stated that they will continue putting Tom Clancy's name on future Tom Clancy titles out of respect for the late author.
</item 7>

<item 8>
Tom Clancy's Net Force Explorers: Duel Identity
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 8>

<item 9>
Joe McGinniss
Joseph R. McGinniss, Sr. (December 9, 1942 – March 10, 2014), known as Joe McGinniss, was an American non-fiction writer and novelist.

 The author of twelve books, he first came to prominence with the best-selling "The Selling of the President 1968" which described the marketing of
then-presidential candidate Richard Nixon.

 He is popularly known for his trilogy of bestselling true crime books — "Fatal Vision", "Blind Faith" and "Cruel Doubt" — which were adapted into TV miniseries
in the 1980s and 90s.

 His last book was "The Rogue: Searching for the Real Sarah Palin", an account of Sarah Palin, the former governor of Alaska who was the 2008 Republican
vice-presidential nominee.
</item 9>

<item 10>
Michael Cunningham
Michael Cunningham (born November 6, 1952) is a U.S. novelist and screenwriter.

 He is best known for his 1998 novel "The Hours", which won the Pulitzer Prize for Fiction and the PEN/Faulkner Award in 1999.

 Cunningham is a senior lecturer of creative writing at Yale University.
</item 10>

<item 11>
Tom Clancy
Thomas Leo "Tom" Clancy Jr. (April 12, 1947 – October 1, 2013) was an American novelist best known for his technically detailed espionage and military-science
story lines set during and after the Cold War.

 Seventeen of his novels were bestsellers, and more than 100 million copies of his books are in print.

 His name was also used on movie scripts written by ghost writers, nonfiction books on military subjects, and video games.

 He was a part-owner of the Baltimore Orioles and vice-chairman of their community activities and public affairs committees.
</item 11>

<item 12>
Lionel Snell
Ramsey Dukes is the current and most well-known pen name of Lionel Snell, a contemporary English magician, publisher and author on magic and philosophy.

 He has also under the pen names Lemuel Johnston.

 Angerford and Lea, Adamai Philotunus and Per Anum Ad Astra.

 His regular satirical column "The Satanist's Diary" was published in the magazine "Aquarian Arrow" during the 1980s and early 1990s under the pen name The Hon
Hugo C StJ l'Estrange and included a multitude of other pen names as contributors.
</item 12>

<item 13>
Tom Clancy's Net Force Explorers: Safe House
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 13>

<item 14>
Tom Clancy's Net Force Explorers: Death Match
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 14>

<item 15>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 15>

<item 16>
Tom Clancy's Net Force Explorers: Deathworld
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 16>

<item 17>
Michael Herr
Michael David Herr (April 13, 1940 – June 23, 2016) was an American writer and war correspondent, known as the author of "Dispatches" (1977), a memoir of his
time as a correspondent for "Esquire magazine" (1967–1969) during the Vietnam War.

 The book was called the best "to have been written about the Vietnam War" by "The New York Times Book Review"; novelist John le Carré called it "the best book
I have ever read on men and war in our time."

 Herr later was credited with pioneering the literary genre of the nonfiction novel, along with authors such as Truman Capote, Norman Mailer, and Tom Wolfe.
</item 17>

<item 18>
Joel Snape
Joel Snape (born 28 February 1979) is an English author.

 He is most famous for having written the Dylan Douglas series, described by the Daily Telegraph as having the "flavour of a junior Martin Amis."

 He is also GMA-nominated contributor to the UK's Official PlayStation Magazine and unofficial PlayStation magazine PSM3, has written for Venue, and previously
worked as The Boy Next Door, an agony uncle for J-17.

 He was the second person in the world to buy a PlayStation 3 commercially, and is currently the editor at large of the UK edition of Men's Fitness magazine.
</item 18>

<item 19>
David Ignatius
David R. Ignatius (May 26, 1950), is an American journalist and novelist.

 He is an associate editor and columnist for "The Washington Post".

 He also co-hosts PostGlobal, an online discussion of international issues at Washingtonpost.com, with Fareed Zakaria.

 He has written nine novels, including "Body of Lies", which director Ridley Scott adapted into a film.

 He is a former Adjunct Lecturer at the Kennedy School of Government at Harvard University and currently Senior Fellow to the Future of Diplomacy Program.

 He has received numerous honors, including the Legion of Honor from the French Republic, the Urbino World Press Award from the Italian Republic, and a lifetime
achievement award from the International Committee for Foreign Journalism.
</item 19>

<item 20>
John Updike
John Hoyer Updike (March 18, 1932 – January 27, 2009) was an American novelist, poet, short story writer, art critic, and literary critic.

 One of only three writers to win the Pulitzer Prize for Fiction more than once (the others were Booth Tarkington and William Faulkner), Updike published more
than twenty novels, more than a dozen short-story collections, as well as poetry, art and literary criticism and children's books during his career.
</item 20>
=== END ITEM id=c3a8fc99bbf825a6 ===

=== ITEM id=515838adea24ce4c ===
Gold sentences and facts:
Sentence 0: The Regulatory Reform ( Fire Safety ) Order 2005 ( officially listed as The Regulatory Reform ( Fire Safety ) Order 2005 S.I. 2005 No. 1541 ) is a statutory instrument , applicable only in England and Wales . The Order places the responsibility on individuals within an organisation to carry out risk assessments to identify , manage and reduce the risk of fire . The Order was made into law on 7 June 2005 and came into force on 1 October 2006 .
  Fact 0.0: The Regulatory Reform (Fire Safety) Order 2005 is officially listed as The Regulatory Reform (Fire Safety) Order 2005 S.I. 2005 No. 1541.
  Fact 0.1: The Regulatory Reform (Fire Safety) Order 2005 is a statutory instrument.
  Fact 0.2: The Regulatory Reform (Fire Safety) Order 2005 applies only in England and Wales.
  Fact 0.3: The Regulatory Reform (Fire Safety) Order 2005 places the responsibility on individuals within an organisation to carry out risk assessments.
  Fact 0.4: The risk assessments required by the Regulatory Reform (Fire Safety) Order 2005 identify, manage and reduce the risk of fire.
  Fact 0.5: The Regulatory Reform (Fire Safety) Order 2005 was made into law on 7 June 2005.
  Fact 0.6: The Regulatory Reform (Fire Safety) Order 2005 came into force on 1 October 2006.

Retrieved items:
<item 1>
Regulatory Reform (Fire Safety) Order 2005
Regulatory Reform ( Fire Safety ) Order 2005 - wikipedia Regulatory Reform ( Fire Safety ) Order 2005 Jump to : navigation , search The Regulatory Reform ( Fire
Safety ) Order 2005 ( officially listed as The Regulatory Reform ( Fire Safety ) Order 2005 S.I. 2005 No. 1541 ) is a statutory instrument , applicable only in
England and Wales . The Order places the responsibility on individuals within an organisation to carry out risk assessments to identify , manage and reduce the
risk of fire . The Order was made into law on 7 June 2005 and came into force on 1 October 2006 . Guidance for Businesses and Organisation is available in the
form of 16 Government Published documents , with general guidance , a 5 - Step Checklist and 12 documents pertaining specifically to a particular type of
business premises . It does not normally apply to domestic premises . Contents ( hide ) 1 Guides 2 See also 3 References 4 External links Guides ( edit ) The
guides available are Do you have paying guests ?
</item 1>

<item 2>
UK corporation tax increasingly aligned with GAAP: legislation from 1993 addressed exchange gains/losses, financial instruments, loans and rental premiums; the
1998 Finance Act generally tied trading and rental profits to GAAP, subject to exceptions and other law. A 10% oil-and-gas supplementary charge began in 2002,
and 2005 measures accelerated some tax payments. Further 2005 life-assurance changes prompted major industry concerns. Corporation tax must be authorized
annually by Parliament through
</item 2>

<item 3>
The UK first criminalized endangering others through “furious driving” in 1832. Numeric speed limits followed in the Locomotive Acts: 10 mph in 1861, reduced in
1865 to 2 mph in towns and 4 mph in rural areas. The 1896 Act raised the limit to 14 mph; this change is commemorated by the annual London to Brighton Veteran
Car Run.
</item 3>

<item 4>
Indian High Courts Act 1861
1994 The Prohibition of Child Marriage Act , 2006 The Scheduled Tribes and Other Traditional Forest Dwellers ( Recognition of Forest Rights ) Act , 2006 Street
Vendors Act , 2014 State Laws Anti-Superstition and Black Magic Act The Bombay Prohibition Act , 1949 Bombay Prohibition ( Gujarat Amendment ) 2009 Chhattisgarh
Food Security Act , 2012 Maharashtra Control of Organised Crime Act The Gujarat Local Authorities Laws ( Amendment ) Bill , 2009 Puducherry Prevention of
Anti-Social Activities Act State Reorganisation Andhra Pradesh Reorganisation Act , 2014 Bihar Reorganisation Act , 2000 Madhya Pradesh Reorganisation Act ,
2000 Punjab Reorganisation Act , 1966 States Reorganisation Act , 1956 Uttar Pradesh Reorganisation Act , 2000 Terrorism Unlawful Activities ( Prevention ) Act
Transport Aircraft Act Motor Vehicles Act , 1988 National Waterways Act , 2016 Inland Vessels Act Metro Railways Act , 1978 Metro Railway Act , 2002
Organisation / Body Chartered Accountants Act , 1949 Companies Act 2013 Gram Nyayalayas Act ,
</item 4>

<item 5>
Director standards have shifted from the subjective skill test in *Re City Equitable Fire Insurance* (1925)—based on a director’s knowledge and experience—to a
more demanding approach. *Dorchester Finance v Stebbing* (1989) distinguished skill from diligence, requiring care an ordinary person would take for themselves.
Modern tests assess skill and diligence both objectively and subjectively; the UK Companies Act 2006 codifies this approach. Remedies include injunctions,
damages, restoration of company property
</item 5>

<item 6>
United Kingdom corporation tax
In 2002 it introduced a separate 10 % supplementary charge on profits from oil and gas extraction businesses , and Finance Act 2005 contained measures to
accelerate when oil and gas extraction business have to pay tax . Instead of paying their tax in four equal instalments in the seventh , tenth , thirteenth and
sixteenth month after the accounting period starts , they will be required to consolidate their third and fourth payments and pay them in the thirteenth month ,
creating a cash flow advantage for the government. Finance ( No. 2 ) Act 2005 continued measures specifically relating to life assurance companies . When
originally announced ( as Finance ( No. 3 ) Bill 2005 ) Legal & General told the Stock Exchange that £ 300 m had been wiped off its value , and Aviva ( Norwich
Union ) announced that the tax changes would cost its policy holders £ 150 m . Method of charge ( edit ) Powers to collect corporation tax must be passed
annually by parliament , otherwise there is no authority to collect it . The charge for the financial year ( beginning 1 April each year ) is imposed by
successive finance acts .
</item 6>

<item 7>
Regulatory Reform (Fire Safety) Order 2005
Fire safety risk assessment : animal premises and stables Fire safety risk assessment : means of escape for disabled people Fire safety risk assessment : open -
air events and venues Fire safety risk assessment : transport premises and facilities Fire safety risk assessment : healthcare premises Fire safety risk
assessment : residential care premises Fire safety risk assessment : theatres , cinemas and similar premises Making your premises safe from fire Fire safety
risk assessment : 5 - step checklist Fire safety risk assessment : factories and warehouses Fire safety risk assessment : large places of assembly Fire safety
risk assessment : small and medium places of assembly Fire safety risk assessment : educational premises Fire safety risk assessment : sleeping accommodation
Fire safety risk assessment : offices and shops See also ( edit ) Fire services in the United Kingdom References ( edit ) Jump up ^ The Regulatory Reform ( Fire
Safety ) Order 2005 , England & Wales Retrieved on 20 March 2014 Jump up ^ The Regulatory Reform ( Fire Safety ) Order 2005 , England & Wales Retrieved on 20
march 2014 Jump up ^ Fire safety law and guidance documents for business Retrieved on 20 march 2014 External links ( edit ) The Regulatory Reform ( Fire Safety
) Order 2005 Retrieved from `` https://en.
</item 7>

<item 8>
United Kingdom corporation tax
Finance Acts ( 1965 -- ) , HMSO . From 1998 onwards , consolidation took place , into the Income and Corporation Taxes Act 1988 , the Taxation of Chargeable
Gains Act and the Capital Allowances Act 2001 . `` Reform of corporation tax -- A consultation document '' ( PDF ) . Inland Revenue ( now HMRC ) , and HM
Treasury . August 2002 . Archived from the original ( PDF ) on 6 February 2007 . Retrieved 17 May 2007 . `` Corporation tax reform -- A consultation document ''
( PDF ) . Inland Revenue ( now HMRC ) , and HM Treasury . August 2003 . Archived from the original ( PDF ) on 12 April 2007 . Retrieved 17 May 2007 . ``
Corporation tax reform -- Technical note '' ( PDF ) . Inland Revenue ( now HMRC ) . December 2004 . Archived from the original ( PDF ) on 21 February 2007 .
Retrieved 17 May 2007 . `` Key economic events 1955 -- 1979 '' .
</item 8>

<item 9>
Central London Property Trust Ltd v High Trees House Ltd
In my opinion , the time has now come for the validity of such a promise to be recognized . The logical consequence , no doubt is that a promise to accept a
smaller sum in discharge of a larger sum , if acted upon , is binding notwithstanding the absence of consideration : and if the fusion of law and equity leads
to this result , so much the better . That aspect was not considered in Foakes v. Beer ( 1884 ) 9 App . Cas. 605 . At this time of day however , when law and
equity have been joined together for over seventy years , principles must be reconsidered in the light of their combined effect . It is to be noticed that in
the Sixth Interim Report of the Law Revision Committee , pars. 35 , 40 , it is recommended that such a promise as that to which I have referred should be
enforceable in law even though no consideration for it has been given by the promisee . It seems to me that , to the extent I have mentioned , that result has
now been achieved by the decisions of the courts .
</item 9>

<item 10>
The references document UK corporation tax law and reform, including Finance Acts from 1965 onward, the 1988 Income and Corporation Taxes Act, the 1992 Taxation
of Chargeable Gains Act, and the 2001 Capital Allowances Act. From 1998, legislation was consolidated into these acts. HMRC, the Inland Revenue, and HM Treasury
published reform consultations in 2002 and 2003 and a technical note in 2004.
</item 10>

<item 11>
United Kingdom corporation tax
Retrieved 13 April 2007 Jump up ^ Finance Act 1993 ( c. 34 ) , HMSO , ISBN 0 - 10 - 543493 - 0 Retrieved on 9 May 2007 Jump up ^ Finance Act 1994 , HMSO , ISBN
0 - 10 - 540994 - 4 Retrieved on 9 May 2007 Jump up ^ Finance Act 1996 , HMSO , ISBN 0 - 10 - 540896 - 4 Retrieved on 9 May 2007 Jump up ^ Finance Act 1997 ,
HMSO , ISBN 0 - 10 - 541697 - 5 Retrieved on 9 May 2007 ^ Jump up to : Finance Act 1998 , HMSO , ISBN 0 - 10 - 543698 - 4 Retrieved on 9 May 2007 Jump up ^
Company Taxation Manual CTM40750 -- Particular bodies : Lloyd 's underwriting agents , HMRC .
</item 11>

<item 12>
National Flood Insurance Program
The CBRA enacted a set of maps depicting the John H. Chafee Coastal Barrier Resources System ( CBRS ) in which federal flood insurance is unavailable for new or
significantly improved structures . The National Flood Insurance Reform Act of 1994 codified the Community Rating System ( an incentive program that encourages
communities to exceed the minimal federal requirements for development within floodplains ) within the NFIP . The program was further amended by the Flood
Insurance Reform Act of 2004 , with the goal of reducing `` losses to properties for which repetitive flood insurance claim payments have been made . '' The
Biggert -- Waters Flood Insurance Reform Act of 2012 ( Biggert - Waters ) modified the NFIP . At the conclusion of 2011 , as Congress passed Biggert - Waters ,
the NFIP cumulative debt was over $17 billion . A core principle of Biggert - Waters was to change the NFIP premiums to match actuarial risk - based premiums
that better reflected the expected losses and real risk of flooding . These changes included removing discounts to many policies which were being sold below
actual actuarial risk targets and eliminating `` grandfathering '' of older rates .
</item 12>

<item 13>
The Wikipedia page is titled “Regulatory Reform (Fire Safety) Order 2005” and is categorized under UK fire and rescue and 2005 statutory instruments. It was
last edited on 5 December 2014 and is available under the Creative Commons Attribution-ShareAlike License.
</item 13>

<item 14>
Key UK corporation tax reforms included: Finance Act 2002 relief from chargeable gains on disposals of substantial shareholdings in trading companies and
groups; and Finance Act 2004 introduction of UK-to-UK transfer-pricing rules, merger of thin-capitalisation rules into transfer pricing, and extension of
management-expense deductions to companies beyond investment companies, while barring deductions for capital items. The source also lists related legislation
and references.
</item 14>

<item 15>
Finance Act 2004 linked investment-business management-expense deductions to financial-statement figures and required disclosure of certain tax-avoidance
schemes by promoters and users. Since 2005, EU-listed companies have used EU-modified IFRS; other UK firms may opt in, and corporation tax increasingly follows
IFRS profits, with exceptions for some financial instruments and anti-arbitrage measures. Before 2013, the UK relied on targeted anti-avoidance rules, including
restrictions on interest
</item 15>

<item 16>
Indian High Courts Act 1861
2015 National Security Act ( India ) Protection of Women from Domestic Violence Act , 2005 Scheduled Caste and Scheduled Tribe ( Prevention of Atrocities ) Act
, 1989 Education Indian Institutes of Management Act , 2017 Institutes of Technology Act , 1961 National Institutes of Technology Act , 2007 Right of Children
to Free and Compulsory Education Act , 2009 University Grants Commission Act , 1956 Environment Air ( Prevention and Control of Pollution ) Act Biological
Diversity Act , 2002 CAMPA bill Environment Protection Act , 1986 Indian Forest Act , 1927 National Green Tribunal Act Prevention of Cruelty to Animals Act
Protection of Plant Varieties and Farmers ' Rights Act , 2001 Wildlife Protection Act , 1972 Financial Aadhaar ( Targeted Delivery of Financial and other
Subsidies , benefits and services ) Act , 2016 Banking Regulation Act , 1949 Conservation of Foreign Exchange and Prevention of Smuggling Activities Act
Depositories Act The Electricity Act , 2003 Expenditure Tax Act , 1987 Finance Act ( India ) Fiscal Responsibility and Budget Management Act ,
</item 16>

<item 17>
The Regulatory Reform (Fire Safety) Order 2005 (S.I. 2005/1541) applies in England and Wales. Made on 7 June 2005 and effective from 1 October 2006, it requires
responsible individuals in organisations to assess, manage and reduce fire risks. It generally excludes domestic premises. Government guidance includes a
five-step checklist and sector-specific advice for premises such as workplaces, schools, healthcare facilities and venues.
</item 17>

<item 18>
Regulatory Reform (Fire Safety) Order 2005
wikipedia.org/w/index.php?title=Regulatory_Reform_(Fire_Safety)_Order_2005&oldid=636696481 '' Categories : Fire and rescue in the United Kingdom Statutory
Instruments of the United Kingdom 2005 in British law Talk Contents About Wikipedia Add links This page was last edited on 5 December 2014 , at 01 : 52 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 18>

<item 19>
Board of directors
Common law duties of care and skill ( edit ) Traditionally , the level of care and skill which has to be demonstrated by a director has been framed largely with
reference to the non-executive director . In Re City Equitable Fire Insurance Co ( 1925 ) Ch 407 , it was expressed in purely subjective terms , where the court
held that : `` a director need not exhibit in the performance of his duties a greater degree of skill than may reasonably be expected from a person of his
knowledge and experience . '' ( emphasis added ) However , this decision was based firmly in the older notions ( see above ) that prevailed at the time as to
the mode of corporate decision making , and effective control residing in the shareholders ; if they elected and put up with an incompetent decision maker ,
they should not have recourse to complain . However , a more modern approach has since developed , and in Dorchester Finance Co Ltd v Stebbing ( 1989 ) BCLC 498
the court held that the rule in Equitable Fire related only to skill , and not to diligence . With respect to diligence , what was required was : `` such care
as an ordinary man might be expected to take on his own behalf . ''
</item 19>

<item 20>
Indian High Courts Act 1861
2005 The Foreigners Act , 1946 Repealed Pre-Independence Age of Consent Act , 1891 Caste Disabilities Removal Act , 1850 Criminal Tribes Act Hindu Widows '
Remarriage Act , 1856 English Education Act 1835 Prevention of Seditious Meetings Act , 1907 Post-Independence Anti-Copying Act , 1992 Foreign Exchange
Regulation Act Gift Tax Act , 1958 Illegal Migrants ( Determination by Tribunal ) Act , 1983 Interest Tax Act , 1974 Maintenance of Internal Security Act
Prevention of Terrorism Act , 2002 Terrorist and Disruptive Activities ( Prevention ) Act The Gold ( Control ) Act , 1968 Wealth Tax Act , 1957 Bills Proposed
Foreign Education Providers Bill , 2013 Geospatial Information Regulation Bill Gujarat Control of Organised Crime Act Marriage Laws Amendment Bill Road
Transport and Safety Bill Uniform civil code Lapsed Judges Assets Bill Women 's Reservation Bill Retrieved from `` https://en.wikipedia.org/w/index.
</item 20>
=== END ITEM id=515838adea24ce4c ===

=== ITEM id=31bdb4bff9d65c77 ===
Gold sentences and facts:
Sentence 0: Downton Abbey is a British period drama television series created by Julian Fellowes and co-produced by Carnival Films and Masterpiece . It first aired on ITV in the United Kingdom on 26 September 2010 , and on PBS in the United States on 9 January 2011 , as part of the Masterpiece Classic anthology . Six series have been made , the sixth airing in the autumn of 2015 in the UK and Ireland , and in January 2016 in the United States . On 26 March 2015 , the sixth series was confirmed to be the final series , with the final episode airing in the UK on 25 December 2015 on ITV . During the course of the programme , 52 episodes of Downton Abbey aired over six series .
  Fact 0.0: Downton Abbey is a British period drama television series.
  Fact 0.1: Downton Abbey was created by Julian Fellowes.
  Fact 0.2: Downton Abbey was co-produced by Carnival Films and Masterpiece.
  Fact 0.3: Downton Abbey first aired on ITV in the United Kingdom on 26 September 2010.
  Fact 0.4: Downton Abbey first aired on PBS in the United States on 9 January 2011.
  Fact 0.5: The PBS airing was part of the Masterpiece Classic anthology.
  Fact 0.6: Six series of Downton Abbey have been made.
  Fact 0.7: The sixth series aired in the autumn of 2015 in the UK and Ireland.
  Fact 0.8: The sixth series aired in January 2016 in the United States.
  Fact 0.9: On 26 March 2015, the sixth series was confirmed to be the final series.
  Fact 0.10: The final episode of Downton Abbey aired in the UK on 25 December 2015 on ITV.
  Fact 0.11: 52 episodes of Downton Abbey aired over six series.

Retrieved items:
<item 1>
List of Downton Abbey episodes
List of Downton Abbey episodes - Wikipedia List of Downton Abbey episodes Jump to : navigation , search This article 's plot summaries may be too long or
excessively detailed . Please help improve them by removing unnecessary details and making them more concise . ( January 2016 ) ( Learn how and when to remove
this template message ) Downton Abbey is a British period drama television series created by Julian Fellowes and co-produced by Carnival Films and Masterpiece .
It first aired on ITV in the United Kingdom on 26 September 2010 , and on PBS in the United States on 9 January 2011 , as part of the Masterpiece Classic
anthology . Six series have been made , the sixth airing in the autumn of 2015 in the UK and Ireland , and in January 2016 in the United States . On 26 March
2015 , the sixth series was confirmed to be the final series , with the final episode airing in the UK on 25 December 2015 on ITV . During the course of the
programme , 52 episodes of Downton Abbey aired over six series .
</item 1>

<item 2>
List of Downton Abbey episodes
Michael Gregson is about to depart for Germany ; if he becomes a German citizen , he may be able to divorce his insane wife . Lady Rosamund discovers that Edith
spent the night with Gregson , and warns her about damaging her reputation . Lord Gillingham follows Mary back from London and proposes marriage . She refuses ,
saying she is still grieving Matthew 's death . 30 5 `` Episode Five '' Philip John Julian Fellowes 20 October 2013 ( 2013 - 10 - 20 ) 11.39 May 1922 . Alfred
applies to a chef training program at The Ritz , under Escoffier , but is turned down . Carson considers re-hiring Mr Molesley if Alfred leaves , but Molesley ,
unhappy at being demoted to a footman , dithers too long over the offer , and loses the opportunity . Thomas pressures Cora 's new lady 's maid , Baxter , to
spy on everyone for him . When a tenant farmer dies owing significant back rent , Mary and Tom want to end the lease and run the farm themselves .
</item 2>

<item 3>
List of Downton Abbey episodes
overall No. in series Title Directed by Written by Original air date UK viewers ( millions ) 26 `` Episode One '' David Evans Julian Fellowes 22 September 2013
( 2013 - 09 - 22 ) 11.96 February 1922 . Six months on , a distraught Lady Mary mourns Matthew , and feels little motherly love for baby George , now six months
old . Lord Grantham and Branson dispute the management of the estate and struggle to pay death duties . Miss O'Brien suddenly leaves to serve Lady Flintshire ,
on her way to India . Needing a maid in a hurry , Cora hires former maid Edna , who has trained as a lady 's maid , on the strength of the reference which Tom
persuaded Mrs Hughes to give her ; Carson and Mrs Hughes see trouble ahead , and warn Tom to keep his distance . Miss West , the nanny of George and Sybbie ,
Mary 's son and Tom 's daughter , respectively , acts insolently with Thomas , and the underbutler lets Cora know of her tendency to leave them to their own
devices .
</item 3>

<item 4>
List of Downton Abbey episodes
45 Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 16 `` Christmas at Downton Abbey '' Brian Percival
Julian Fellowes 25 December 2011 ( 2011 - 12 - 25 ) 12.11 Series 3 ( 2012 ) ( edit ) ITV confirmed the commissioning of a third series on 3 November 2011 . It
entered production in early 2012 , and began airing 16 September 2012 on ITV and aired in the United States beginning 6 January 2013 . Series 3 No . overall No.
in series Title Directed by Written by Original air date UK viewers ( millions ) 17 `` Episode One '' Brian Percival Julian Fellowes 16 September 2012 ( 2012 -
09 - 16 ) 11.43 7.9 ( PBS ) March / April 1920 . Cora 's mother , Martha Levinson , sweeps into Downton for Matthew and Mary 's wedding , aggravating the
Dowager Countess ( among others ) with her critical and `` revolutionary '' American way of seeing things .
</item 4>

<item 5>
List of Downton Abbey episodes
Bates and Anna plan their future , and contemplate selling Bates 's mother 's house in London and buying a house or hotel nearby to let out . Daisy feels let
down by the Labour government , and is no longer keen to continue studying , but Molesley and Mr Mason persuade her otherwise . Tom has written to his cousin in
Boston about moving to the United States . Lord Merton 's two sons are rude and insolent to Isobel during dinner ; Larry , who had at an earlier dinner insulted
Tom and drugged his drink , sneers that Isobel is a middle - class woman who can not possibly succeed in her public role as his father 's wife . His angry
father orders him to leave . Atticus proposes to Rose . Robert 's beloved dog Isis is ill with cancer . He and Cora take her into their bed to comfort her in
her final hours .
</item 5>

<item 6>
List of Downton Abbey episodes
Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 52 `` The Finale '' Michael Engler Julian Fellowes 25
December 2015 ( 2015 - 12 - 25 ) 11.22 29 September -- 31 December 1925 : Carson fumbles serving dinner when his hands begin shaking , suffering from an
unspecified hereditary disease his family called ' the palsy ' . Thomas secures a job with an elderly couple with a staff of only three , but is unhappy there .
Edith offers to expand Spratt 's magazine column to a whole page ; Denker discovers Spratt 's secret , and tries to get him dismissed by revealing it to the
Dowager Countess , but she finds the column jolly amusing and keeps him on . Molesley leaves service when the Headmaster offers him a teaching position , plus a
cottage ; upon parting , he and Baxter finally express their mutual romantic affection . Lord Merton tells Isobel he suffers from pernicious anaemia , but still
wants to marry her .
</item 6>

<item 7>
List of Downton Abbey episodes
Series 6 No . overall No. in series Title Directed by Written by Original air date UK viewers ( millions ) 44 `` Episode One '' Minkie Spiro Julian Fellowes 20
September 2015 ( 2015 - 09 - 20 ) 10.32 April 1925 . Big changes are afoot . Robert anticipates having to cut costs and reduce staff , worrying Carson . Mrs
Hughes , nervous she will be embarrassed when performing her wifely duties after marrying Carson , asks Mrs Patmore to sound him out ; after much embarrassment
, Carson says he expects them to have a full marriage , which reassures Mrs Hughes . The local hospital is threatened with a take - over by the larger County
Hospital ; the board is split , with Violet objecting , and Isobel approving in the name of efficiency . Rita Bevan , a former chambermaid at the hotel where
Mary and Lord Gillingham stayed , attempts to blackmail Mary by exposing their tryst .
</item 7>

<item 8>
List of Downton Abbey episodes
With the future of Downton hanging in the balance , Mary and the Dowager Countess conspire to show Downton at its grandest to persuade Mrs Levinson to give
Downton more money and save them from financial ruin . Their attempts are impeded by the oven breaking down , giving Mrs Levinson a chance to take over running
the party herself in radical fashion . She reveals , when finally asked for help , that though she will `` entertain them in New York '' she can not provide
them with money , as her own late husband tied it up in the estate , much as Violet 's did . She tells them they have to adapt to the changing world , and
states her intent to return to America . Meanwhile downstairs , O'Brien and Thomas wage war against one another due to Alfred 's recent promotion to valet to
Matthew , whilst Mrs Levinson 's maid takes a shine to Alfred . Mrs Hughes faces a cancer scare that she shares only with Mrs Patmore and Doctor Clarkson , and
Isobel Crawley finds that Ethel has become a prostitute .
</item 8>

<item 9>
List of Downton Abbey episodes
Molesley and Baxter take a photo of Bates to different pubs in York , and find the one where he had lunch on the day in question , proving he was not in London
when Green was killed . The witness who identified Anna becomes uncertain , and she is released on bail . A big Christmas party is held for the Downton
household . It also serves as a goodbye party for Tom , who has found work as a writer in America and will be taking his daughter Sybbie with him . Bates
returns and enjoys a tender reunion with Anna . During a private break , Violet confesses to Isobel that she and Prince Kuragan had attempted to run away
together . Series 6 ( 2015 ) ( edit ) The sixth series premiered on 20 September 2015 in the UK and on 3 January 2016 in the United States . This series was the
last , the 2015 Christmas special titled `` The Finale '' . Due to increasingly popular ratings worldwide , a film is said to be in production . Series 6 No .
overall No.
</item 9>

<item 10>
List of Downton Abbey episodes
33 11 `` Episode Four '' Brian Kelly Julian Fellowes 9 October 2011 ( 2011 - 10 - 09 ) 11.30 12 5 `` Episode Five '' Brian Kelly Julian Fellowes 16 October 2011
( 2011 - 10 - 16 ) 11.59 13 6 `` Episode Six '' Andy Goddard Julian Fellowes 23 October 2011 ( 2011 - 10 - 23 ) 11.33 14 7 `` Episode Seven '' James Strong
Julian Fellowes 30 October 2011 ( 2011 - 10 - 30 ) 12.26 15 8 `` Episode Eight '' James Strong Julian Fellowes 6 November 2011 ( 2011 - 11 - 06 ) 12.45
Christmas special No .
</item 10>
=== END ITEM id=31bdb4bff9d65c77 ===

=== ITEM id=a82559164ccc2349 ===
Gold sentences and facts:
Sentence 0: `` The Gift of the Magi '' is a short story , written by O. Henry ( a pen name for William Sydney Porter ) , about a young husband and wife and how they deal with the challenge of buying secret Christmas gifts for each other with very little money . As a sentimental story with a moral lesson about gift - giving , it has been a popular one for adaptation , especially for presentation at Christmas time . The plot and its twist ending are well - known , and the ending is generally considered an example of comic irony . It was allegedly written at Pete 's Tavern on Irving Place in New York City .
  Fact 0.0: The Gift of the Magi is a short story.
  Fact 0.1: The Gift of the Magi was written by O. Henry.
  Fact 0.2: O. Henry is a pen name for William Sydney Porter.
  Fact 0.3: The Gift of the Magi is about a young husband and wife.
  Fact 0.4: The husband and wife deal with the challenge of buying secret Christmas gifts for each other with very little money.
  Fact 0.5: The Gift of the Magi is a sentimental story with a moral lesson about gift-giving.
  Fact 0.6: The Gift of the Magi has been a popular story for adaptation.
  Fact 0.7: The Gift of the Magi has been especially popular for presentation at Christmas time.
  Fact 0.8: The plot of The Gift of the Magi is well-known.
  Fact 0.9: The twist ending of The Gift of the Magi is well-known.
  Fact 0.10: The ending of The Gift of the Magi is generally considered an example of comic irony.
  Fact 0.11: The Gift of the Magi was allegedly written at Pete's Tavern on Irving Place in New York City.

Retrieved items:
<item 1>
The Gift of the Magi
Henry The Gift of the Magi public domain audiobook at LibriVox O'Henry's `` The Gift of the Magi '' : Common Core Exemplar from NEH 's EDSITEment `` The Gift of
the Magi '' study guide , teacher resources , themes , quotes ( hide ) O. Henry Short stories `` The Duplicity of Hargraves '' ( 1902 ) `` A Retrieved
Reformation '' ( 1903 ) `` The Cop and the Anthem '' ( 1904 ) `` The Gift of the Magi '' ( 1905 ) `` Conscience in Art '' ( 1907 ) `` The Last Leaf '' ( 1907 )
`` The Third Ingredient '' ( 1908 ) `` The Ransom of Red Chief '' ( 1910 ) `` Makes the Whole World Kin '' ( 1911 ) Novels Cabbages and Kings ( 1904 ) Story
collections The Four Million ( 1906 ) Roads of Destiny ( 1909 ) Whirligigs ( 1910 ) Waifs and Strays ( 1917 ) Related O. Henry Award William Sidney Porter House
O. Henry House and Museum O. Henry Hall O.
</item 1>

<item 2>
Santa Claus
We are all sad ; no loud , jovial laugh from our boys is heard . Christmas Eve , which has ever been gaily celebrated here , which has witnessed the popping of
firecrackers ... and the hanging up of stockings , is an occasion now of sadness and gloom . I have nothing even to put in 8 - year - old daughter Sadai 's
stocking , which hangs so invitingly for Santa Claus . How disappointed she will be in the morning , though I have explained to her why he can not come . Poor
children ! Why must the innocent suffer with the guilty ? '' Diary of Dolly Lunt Burge , a Maine native , widow of Thomas Burge , and resident living c. 40
miles southeast of Atlanta near Covington , Georgia . This entry from Mrs. Burge 's diary was five weeks after most of General T. Sherman 's U.S. Army forces
had passed on their blackened - earth `` march across Georgia '' toward Savanna , after the army 's destruction of Atlanta in mid-November 1864 . U.S.
</item 2>

<item 3>
Santa Claus
Hello fellow Santas , Once again we had an informative and fun gathering . Ten Santas were in attendance and we were happy to welcome Karilyn Curran , the chair
person of our up and coming Santa Luncheon for 2011 ... Fashion Show : ... Jonathan Meath ... Jump up ^ `` Understanding What Christmas Gifts Mean to Children
'' by Jenniina Halkoaho and Pirjo Laaksonnen , pages 248 -- 255 in `` Young Consumers '' and their reference to the 1994 article by Otnes , Cele , Kyungseung
Kim , and Young Chan Kim . `` Yes , Virginia , There is a Gender Difference : Analyzing Children 's Requests to Santa Claus . '' in the Journal of Popular
Culture , Vol. 28 , no . 1 ( Summer 1994 ) , pp. 17 -- 29 ^ Jump up to : `` Santa Claus receives more than six million letters annually and growing , 20 Dec
2007 '' . Asian Tribune . Retrieved 12 December 2010 . ^ Jump up to : `` No small job for postal elves , 15 Dec 2010 '' . Universal Postal Union -- UPU .
</item 3>

<item 4>
The Gift of the Magi
In 1992 , in Rugrats episode 27 `` The Santa Experience '' , Phil does n't know what to get Lil , so Angelica convinces him to give up his precious Reptar to
get Lil markers for her Color Me book , and then convinces Lil to give up the Color Me book to get a space helmet for Phil 's Reptar even though Angelica was
now in possession of it . The twins both believe the sacrifice is the greatest gift of all , leaving Angelica in bitter Christmas spirits until she returns the
original gifts . The Squirrel Nut Zippers song `` Gift of the Magi '' from their 1998 album Christmas Caravan is a duet sung from the point of view of both Jim
and Della . Emmet Otter 's Jug - Band Christmas , which is a twist on `` The Gift of the Magi '' , is a children 's storybook by Russell Hoban which was first
published in 1971 . In 1977 , Muppet creator Jim Henson produced a one - hour television adaptation of the story , filmed in Toronto for HBO in the United
States and CBC in Canada .
</item 4>

<item 5>
The Gift of the Magi
Joni Mitchell wrote and performed , but never recorded , a song based on the story . The opening sketch of the December 10 , 1988 episode of Season 14 of
Saturday Night Live reimagines `` The Gift of the Magi '' as Donald and Ivana Trump ( played by Phil Hartman and Jan Hooks ) selling their yacht Princess and
estate Mar - a-Lago , each in order to pay for a gift intended to adorn the other . References ( edit ) Jump up ^ `` The Gift of the Magi is published -- This
Day in History -- 4 / 10 / 1906 '' . history.com. 2011 . Retrieved November 16 , 2011 . Jump up ^ `` O'Henry and The Gift of the Magi '' . LiteraryTraveler.com
.
</item 5>

<item 6>
The Gift of the Magi
The Greek film directed by Ismene Daskarolis ( 2014 ) places it in the economical crisis of Greece today . The Mexican film Nosotros los pobres includes this
tale as a small sub-plot . There is also a Bulgarian short film adaptation known as `` Darovete na vlahvite '' ( 2013 ) directed by Ivan Abadjiev . An off -
Broadway musical version entitled The Gifts of the Magi premiered at Lamb 's Theatre in New York City in 1984 . Written by Mark St. Germain and Randy Courts ,
the play is regularly produced in schools and regional theaters . In 1955 , in The Honeymooners episode 13 of season 1 , `` ' Twas the Night Before Christmas ''
involves Ralph looking for the perfect present for Alice for Christmas . Without money , he pawns his prized bowling ball to buy her an expensive gift , only to
find out in the end that she bought him a custom bowling ball bag .
</item 6>

<item 7>
Go Tell It on the Mountain (song)
Christmas Christmas Eve Children 's Day Boxing Day Nochebuena Saint Nicholas Day St. Stephen 's Day Sol Invictus Yule In Christianity Biblical Magi Adoration of
the Magi Adoration of the Shepherds Advent Angel Gabriel Annunciation Annunciation to the shepherds Baptism of the Lord Bethlehem Christingle Christmastide
Epiphany Herod the Great Jesus Joseph Mary Massacre of the Innocents flight into Egypt Nativity Fast Nativity of Jesus in art in later culture Nativity scene
Saint Nicholas Star of Bethlehem Twelfth Night In folklore Badalisc La Befana Belsnickel Caganer Christkind Ded Moroz Elves Father Christmas Grýla Jack Frost
Joulupukki Knecht Ruprecht Korvatunturi Krampus Mikulás Miner 's figure Mrs. Claus Nisse / Tomte North Pole Old Man Winter Olentzero Père Fouettard Père Noël
Rudolph the Red - Nosed Reindeer Saint Lucy Santa 's reindeer Santa 's workshop Sinterklaas Tió de Nadal Vertep Yule Cat Yule Lads Zwarte Piet Gift - bringers
Saint Nicholas Santa Claus List of
</item 7>

<item 8>
The Gift of the Magi
The special premiered on HBO on December 17 , 1978 . The special later aired on ABC in 1980 and on Nickelodeon in the 1990s . The special features several
original songs written by songwriter Paul Williams . The sketch comedy show Studio C contains a skit called `` Gift of the Magi '' in which Jim and Della argue
over their gift - giving . The television series My Little Pony : Friendship is Magic has the episode `` The Gift of the Maud Pie '' in which Pinkie Pie gives
Maud a perfect gift , costing her the confetti - using Party Cannon . Maud 's gift in return was confetti for the cannon of which Pinkie Pie had sold . Radio
drama series Adventures in Odyssey features a comedic adaptation of this story in its episode `` Gifts for Madge & Guy '' The animated sketch comedy series
Robot Chicken features a parody of the story in its fourth season , except that Jim does not sell his watch and instead buys Della lingerie , much to her
consternation . Joni Mitchell wrote and performed , but never recorded , a song based on the story .
</item 8>

<item 9>
Santa Claus
Traditions and rituals Chimney tradition Steen 's The Feast of Saint Nicholas The tradition of Santa Claus entering dwellings through the chimney is shared by
many European seasonal gift - givers . In pre-Christian Norse tradition , Odin would often enter through chimneys and fire holes on the solstice . In the
Italian Befana tradition , the gift - giving witch is perpetually covered with soot from her trips down the chimneys of children 's homes . In the tale of Saint
Nicholas , the saint tossed coins through a window , and , in a later version of the tale , down a chimney when he finds the window locked . In Dutch artist Jan
Steen 's painting , The Feast of Saint Nicholas , adults and toddlers are glancing up a chimney with amazement on their faces while other children play with
their toys . The hearth was held sacred in primitive belief as a source of beneficence , and popular belief had elves and fairies bringing gifts to the house
through this portal . Santa 's entrance into homes on Christmas Eve via the chimney was made part of American tradition through the poem `` A Visit from St.
Nicholas '' where the author described him as an elf .
</item 9>

<item 10>
The Gift of the Magi
LiteraryTraveler.com . Jump up ^ Не буду гангстером , дорогая Jump up ^ Mickey 's Once Upon A Christmas on IMDb Jump up ^ O. Henry on IMDb Jump up ^ Raincoat on
IMDb Jump up ^ The Gift of the Magi ( 2014 ) - IMDb Jump up ^ Darovete Na Vlahvite ( 2013 ) - IMDb Jump up ^ St. Germain , Mark ; Courts , Randy ( 1984 ) . The
Gifts of the Magi . New York : Dramatists Play Service , Inc . ISBN 978 - 0 - 8222 - 1461 - 8 Jump up ^ Watch A Trump Christmas from Saturday Night Live on
NBC.com , retrieved 2017 - 08 - 03 External links ( edit ) Wikisource has original text related to this article : The Gift of the Magi `` The Gift of the Magi
'' by O.
</item 10>

<item 11>
Santa Claus
Stephen 's Day Sol Invictus Yule In Christianity Biblical Magi Adoration of the Magi Adoration of the Shepherds Advent Angel Gabriel Annunciation Annunciation
to the shepherds Baptism of the Lord Bethlehem Christingle Christmastide Epiphany Herod the Great Jesus Joseph Mary Massacre of the Innocents flight into Egypt
Nativity Fast Nativity of Jesus in art in later culture Nativity scene Saint Nicholas Star of Bethlehem Twelfth Night In folklore Badalisc La Befana Belsnickel
Caganer Christkind Ded Moroz Elves Father Christmas Grýla Jack Frost Joulupukki Knecht Ruprecht Korvatunturi Krampus Mikulás Miner 's figure Mrs. Claus Nisse /
Tomte North Pole Old Man Winter Olentzero Père Fouettard Père Noël Rudolph the Red - Nosed Reindeer Saint Lucy Santa 's reindeer Santa 's workshop Sinterklaas
Tió de Nadal Vertep Yule Cat Yule Lads Zwarte Piet Gift - bringers Saint Nicholas Santa Claus List of Christmas gift - bringers by country Traditions Advent
calendar Advent candle Advent wreath Boar 's Head Feast Candle arches Cards
</item 11>

<item 12>
The Gift of the Magi
Adaptations ( edit ) The story has been adapted to films , The Sacrifice ( 1909 ) , Love 's Surprises Are Futile ( 1916 ) , The Gift of the Magi ( 1917 ) , a
segment of O. Henry 's Full House ( 1952 ) , The Gift of Love ( 1978 ) , The Gift of the Magi ( 1958 ) , Dary magów ( Poland , 1972 ) , Christmas Eve on Sesame
Street ( 1978 ) , I 'll not be a gangster , love ( Не буду гангстером , дорогая / Nebūsiu gangsteriu , brangioji , USSR , 1978 ) , Mickey 's Once Upon a
Christmas ( 1999 ) , The Gift of the Magi ( 2004 ) and the short film for the Irish band The Script in 2010 called For the First Time . Love , another French
movie , based some of its scenes on this story . Raincoat ( 2004 ) , a Hindi film directed by Rituparno Ghosh is an adaptation of the story .
</item 12>

<item 13>
The Gift of the Magi
Henry Award William Sidney Porter House O. Henry House and Museum O. Henry Hall O. Henry 's Full House ( 1952 ) Strictly Business ( 1962 ) The Trust That Went
Bust Retrieved from `` https://en.wikipedia.org/w/index.php?title=The_Gift_of_the_Magi&oldid=816945958 '' Categories : 1906 short stories Christmas short
stories Irony Short stories by O. Henry Short stories adapted into films Works originally published in the New York World Hidden categories : Pages using
deprecated image syntax Articles with LibriVox links Talk Contents About Wikipedia Wikisource Deutsch فارسی 한국어 Հայերեն 日本 語 ਪੰਜਾਬੀ Português Русский Simple
English Slovenščina Tagalog Українська Tiếng Việt 中文 Edit links This page was last edited on 24 December 2017 , at 22 : 11 . Text is available under the
Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 13>

<item 14>
Go Tell It on the Mountain (song)
Yule Cat Yule Lads Zwarte Piet Gift - bringers Saint Nicholas Santa Claus List of Christmas gift - bringers by country Traditions Advent calendar Advent candle
Advent wreath Boar 's Head Feast Candle arches Cards Carols by Candlelight Cavalcade of Magi Crackers Decorations Events and celebrations Feast of the Seven
Fishes Flying Santa Google Santa Tracker Hampers Las Posadas Letters Lights Markets Meals and feasts Moravian star Nine Lessons and Carols NORAD Tracks Santa
Nutcrackers dolls Ornaments Parades list Piñatas Pyramids Räuchermann Seals Secret Santa Spanbaum Stamps Stockings Tree Twelve Days Wassailing Windows Yule Goat
Yule log By country Australia and New Zealand Denmark Germany Hawaii Hungary Iceland Indonesia Ireland Mexico Norway Philippines Poland Romania Russia Scotland
Serbia Sweden Ukraine Music Carols list Hit singles UK Hit singles US Music books Carols for Choirs The Oxford Book of Carols The New Oxford Book of Carols Piae
Cantiones Other media Films Poetry `` Old Santeclaus with Much Delight '' `` A Visit from St. Nicholas '' Television specials Yule Log In modern society Advent
Conspiracy Black Friday ( partying ) Black Friday ( shopping ) Bronner
</item 14>

<item 15>
The Gift of the Magi
It was allegedly written at Pete 's Tavern on Irving Place in New York City . The story was initially published in The New York Sunday World under the title ``
Gifts of the Magi '' on December 10 , 1905 . It was first published in book form in the O. Henry Anthology The Four Million in April 1906 . Contents ( hide ) 1
Summary 2 Adaptations 3 References 4 External links Summary ( edit ) Mr. James Dillingham Young ( `` Jim '' ) and his wife , Della , are a couple living in a
modest apartment . On Christmas Eve , with only $1.87 in hand , and desperate to find a gift for Jim , Della sells her hair for $20 to a nearby hairdresser
named Madame Sofronie , and eventually finds a platinum pocket watch fob chain for Jim 's watch for $21 . Satisfied with the perfect gift for Jim , Della runs
home and begins to prepare pork chops for dinner . At 7 o'clock , Della sits at a table near the door , waiting for Jim to come home .
</item 15>

<item 16>
The Gift of the Magi
The Gift of the Magi - wikipedia The Gift of the Magi Jump to : navigation , search This article is about the short story . For the Magi that visited baby Jesus
, see Biblical Magi . For other uses , see The Gift of the Magi ( disambiguation ) . `` The Gift of the Magi '' Author O. Henry Country United states Language
English Genre ( s ) Short story Published in The Four Million Publication type Anthology Publication date December 10 , 1905 ( newspaper ) ; April 10 , 1906 (
book ) `` The Gift of the Magi '' is a short story , written by O. Henry ( a pen name for William Sydney Porter ) , about a young husband and wife and how they
deal with the challenge of buying secret Christmas gifts for each other with very little money . As a sentimental story with a moral lesson about gift - giving
, it has been a popular one for adaptation , especially for presentation at Christmas time . The plot and its twist ending are well - known , and the ending is
generally considered an example of comic irony . It was allegedly written at Pete 's Tavern on Irving Place in New York City .
</item 16>

<item 17>
The Gift of the Magi
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
Santa Claus
Nicholas '' where the author described him as an elf . Christmas Eve rituals Santa Claus waves to children from an annual holiday train in Chicago . In the
United States and Canada , children traditionally leave Santa a glass of milk and a plate of cookies ; in Britain and Australia , he is sometimes given sherry
or beer , and mince pies instead . In Denmark , Norway and Sweden , it is common for children to leave him rice porridge with cinnamon sugar instead . In
Ireland it is popular to give him Guinness or milk , along with Christmas pudding or mince pies . In Hungary , St. Nicolaus ( Mikulás ) comes on the night of 5
December and the children get their gifts the next morning . They get sweets in a bag if they were good , and a golden colored birch switch if not . On
Christmas Eve `` Little Jesus '' comes and gives gifts for everyone . In Slovenia , Saint Nicholas ( Miklavž ) also brings small gifts for good children on the
eve of 6 December .
</item 18>

<item 19>
Santa Claus
Božiček ( Christmas Man ) brings gifts on the eve of 25 December , and Dedek Mraz ( Grandfather Frost ) brings gifts in the evening of 31 December to be opened
on New Years Day . Hanging up stockings for Santa Claus , Ohio , 1928 New Zealander , British , Australian , Irish , Canadian , and American children also leave
a carrot for Santa 's reindeer , and are told that if they are not good all year round that they will receive a lump of coal in their stockings , although the
actual practice of giving coal is now considered archaic . Children following the Dutch custom for sinterklaas will `` put out their shoe '' ( leave hay and a
carrot for his horse in a shoe before going to bed , sometimes weeks before the sinterklaas avond ) . The next morning they will find the hay and carrot
replaced by a gift ; often , this is a marzipan figurine . Naughty children were once told that they would be left a roe ( a bundle of sticks ) instead of
sweets , but this practice has been discontinued . Other Christmas Eve Santa Claus rituals in the United States include reading A Visit from St.
</item 19>

<item 20>
The Gift of the Magi
Unusually late , Jim walks in and immediately stops short at the sight of Della , who had previously prayed that she was still pretty to Jim . Della then admits
to Jim that she sold her hair to buy him his present . Jim gives Della her present -- an assortment of combs , useless now that her hair is short . Della then
shows Jim the chain she bought for him , to which Jim says he sold his watch to get the money to buy her combs . Although Jim and Della are now left with gifts
that neither one can use , they realize how far they are willing to go to show their love for each other , and how priceless their love really is . The story
ends with the narrator comparing the pair 's mutually sacrificial gifts of love with those of the Biblical Magi .
</item 20>
=== END ITEM id=a82559164ccc2349 ===
