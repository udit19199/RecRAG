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

=== ITEM id=da26b4c781aa5fec ===
Gold sentences and facts:
Sentence 0: Loyalists were American colonists who remained loyal to the British Crown during the American Revolutionary War . At the time they were often called Tories , Royalists , or King 's Men . They were opposed by the Patriots , those who supported the revolution and called them `` persons inimical to the liberties of America '' . Prominent Loyalists repeatedly assured the British government that many thousands of loyalists would spring to arms and fight for the crown . The British government acted in expectation of that , especially in the southern campaigns in 1780 - 81 . In practice , the number of loyalists in military service was far lower than expected . Across the colonies , Patriots watched suspected Loyalists very closely , and would not tolerate any organized Loyalist opposition . Many outspoken or militarily active loyalists were forced to flee , especially to their stronghold of New York City . William Franklin , the royal governor of New Jersey and son of Patriot leader Benjamin Franklin , became the leader of the Loyalists after his release from a Patriot prison in 1778 . He worked to build Loyalist military units to fight in the war , but the number of volunteers was much fewer than London expected .
  Fact 0.0: Loyalists were American colonists who remained loyal to the British Crown during the American Revolutionary War.
  Fact 0.1: Loyalists were called Tories, Royalists, or King's Men at the time.
  Fact 0.2: Loyalists were opposed by the Patriots.
  Fact 0.3: The Patriots were those who supported the revolution.
  Fact 0.4: The Patriots called the Loyalists "persons inimical to the liberties of America."
  Fact 0.5: Prominent Loyalists repeatedly assured the British government that many thousands of loyalists would spring to arms and fight for the Crown.
  Fact 0.6: The British government acted in expectation of that, especially in the southern campaigns in 1780-81.
  Fact 0.7: In practice, the number of loyalists in military service was far lower than expected.
  Fact 0.8: Patriots watched suspected Loyalists very closely across the colonies.
  Fact 0.9: Patriots would not tolerate any organized Loyalist opposition.
  Fact 0.10: Many outspoken or militarily active loyalists were forced to flee.
  Fact 0.11: Loyalists fled especially to their stronghold of New York City.
  Fact 0.12: William Franklin was the royal governor of New Jersey.
  Fact 0.13: William Franklin was the son of Patriot leader Benjamin Franklin.
  Fact 0.14: William Franklin became the leader of the Loyalists after his release from a Patriot prison in 1778.
  Fact 0.15: William Franklin worked to build Loyalist military units to fight in the war.
  Fact 0.16: The number of volunteers for William Franklin's Loyalist military units was much fewer than London expected.

Retrieved items:
<item 1>
Loyalist (American Revolution)
Gilbert Stuart painted a portrait of James DeLancey around 1785 . It stays in the collection of the Metropolitan Museum of Art , a bequest of his descendant
George DeLancey Harris , Jr. of New York City & Annapolis Royal , NS . Loyalists in literature ( edit ) See also : Category : American Revolutionary War novels
The Adventures of Jonathan Corncob , Loyal American Refugee ( 1787 ) by Jonathan Corncob . According to Maya Jasanoff , `` traveling to London to file a claim
served as the opening gambit '' for this `` picaresque novel about the American Revolution '' .
</item 1>

<item 2>
Loyalist (American Revolution)
He was involved in an act of hostility on the morning of April 18 , 1778 which is known today as Cheney Clow 's Rebellion . Sir Isaac Coffin , 1st Baronet (
1759 -- 1839 ) , Royal Navy officer and member of a prominent Massachusetts Loyalist family Nathaniel Coffin , Receiver - General of HM Customs of Boston at the
time of the Boston Tea Party John Connolly ( c. 1741 - 1813 ) , planned with Lord Dunmore to raise a regiment of Loyalists and Indians in Canada called the
Loyal Foresters and lead them to Virginia to help Dunmore put down the rebellion Myles Cooper ( 1735 -- 1785 ) , Church of England clergyman President of King
's College in New York City John Singleton Copley ( 1738 -- 1815 ) , innovative American painter Brigadier General Robert Cunningham ( died in Nassau in 1813 at
the age of 74 ) , in 1780 in command of a garrison in South Carolina William Cunningham ( d .
</item 2>

<item 3>
Loyalist (American Revolution)
Approximately half the colonists of European ancestry tried to avoid involvement in the struggle -- some of them deliberate pacifists , others recent immigrants
, and many more simple apolitical folk . The patriots received active support from perhaps 40 to 45 percent of the white populace , and at most no more than a
bare majority . A jury finding from Kentucky County , Virginia in July 1780 , confiscating lands of two men adjudged to be British subject . Daniel Boone was
listed as a member of the jury . Before Calhoon 's work , estimates of the Loyalist share of the population were somewhat higher , at about one - third , but
these estimates are now rejected as too high by most scholars . In 1968 historian Paul H. Smith estimated there were about 400,000 Loyalists , or 16 % of the
white population of 2.25 million in 1780 .
</item 3>

<item 4>
Loyalist (American Revolution)
Joseph Galloway ( 1731 -- 1803 ) , Member of the Pennsylvania Provincial Assembly Grace Growden Galloway ( 1727 - 1783 ) , Female loyalist who documented her
fight for property rights Micajah Ganey ( 1756 -- 1830 ) , Loyalist leader of the Pee Dee defeated by Francis Marion Alexander Garden ( 1720 - 1791 ) Scottish -
born naturalist who lived in Charles Town , SC until fleeing to London in 1783 Dr. Silvester Gardiner ( 1708 -- 1786 ) Massachusetts physician , visionary land
developer who in 1774 added his name to a letter addressed to Massachusetts Royal Governor Thomas Hutchinson , affirming his allegiance to the Loyalist cause
David George ( ca . 1743 -- 1810 ) African - American Baptist preacher and a Black Loyalist from the American South who escaped to British lines in Savannah ,
Georgia ; later he accepted transport to Nova Scotia and land there . He eventually resettled in Freetown , Sierra Leone .
</item 4>

<item 5>
Loyalist (American Revolution)
They were alienated when the Patriots resorted to violence , such as burning houses and tarring and feathering . They wanted to take a middle - of - the road
position and were angry when forced by the Patriots to declare their opposition . They had a long - standing sentimental attachment to Britain ( often with
business and family links ) . They were procrastinators who realized that independence was bound to come someday , but wanted to postpone the moment . They were
cautious and afraid that chaos and mob rule would result . Some were pessimists who lacked the confidence in the future displayed by the Patriots . Others
recalled the dreadful experiences of many Jacobite rebels after the failure of the last Jacobite rebellion as recently as 1745 who often lost their lands when
the Hanoverian government won . Other motives of the Loyalists included : They felt a need for order and believed that Parliament was the legitimate authority .
In New York , powerful families had assembled colony - wide coalitions of supporters , Men long associated with the De Lancey faction went along when its
leadership decided to support the crown .
</item 5>

<item 6>
Loyalist (American Revolution)
Benjamin Franklin to Baron Francis Maseres , June 26 , 1785 ( Opinion of Benjamin Franklin on persons who called themselves `` Loyalists '' , whom he judged
better called `` Royalists '' ) Bibliography of the Loyalist Participation in the American Revolution compiled by the United States Army Center of Military
History `` Black Loyalists : Our History , Our People '' Haldimand Collection The main source for historians in the study of the settlement of the American
Loyalists in Canada . More than 20,000 letters and documents , now fully indexed , and free on the Web . James Chalmers and `` Plain Truth '' ( A Loyalist
Answers Thomas Paine ) The Loyalist Declaration of Independence published in The Royal Gazette , ( New York ) on November 17 , 1781 ( Transcription provided by
Bruce Wallace and posted on The On - Line Institute for Advanced Loyalist Studies . )
</item 6>

<item 7>
Loyalist (American Revolution)
1778 ) , led a band of Tories , commissioned by Lord Dunmore , who upon capture was executed John Randolph ( 1727 -- 1784 ) , King 's Attorney for Virginia Anna
Rawle , a women loyalist who used letter - diaries to spy and transfer information about Rebels in PA to loyalist in New York James Rivington 1734 - 1802
Loyalist editor of Rivington Gazette and a Patriot Spy Colonel Beverley Robinson ( 1723 -- 1792 ) , of New York , Loyal American Regiment Lieutenant - Colonel
Robert Rogers ( 1731 -- 1795 ) , commander of Rogers ' Rangers / Queen 's Rangers to 1777 ( now The Queen 's York Rangers ( 1st American Regiment ) ( RCAC ) ) ,
innovator of ranging tactics Peggy Shippen ( 1760 -- 1804 ) , Philadelphia socialite and second wife of Benedict Arnold John Graves Simcoe ( 1752 -- 1806 ) ,
commander of Queen 's Rangers from 1777 ( now The Queen 's York Rangers ( 1st American Regiment ) ( RCAC ) ,
</item 7>

<item 8>
Loyalist (American Revolution)
Many , like Maryland lawyer Daniel Dulaney , opposed taxation without representation , but would not break their oath to the King or take up arms against him .
In one of his many pamphlets , Dulaney wrote : `` There may be a time when redress may not be obtained . Till then , I shall recommend a legal , orderly , and
prudent resentment '' . Most hoped for a peaceful reconciliation , and were forced to choose sides by the Patriots who took control nearly everywhere in 1775 -
76 . Likely the earliest formal meeting , and use of the term `` royalist '' and the source of the United Empire Loyalist ( `` UEL '' ) acronym , took place in
Boston on October 28 , 1775 . At the meeting , held at the suggestion of General Thomas Gage , these Loyalists formed a society called `` The Loyalist
Associators despite the Unity of the Empire '' .
</item 8>

<item 9>
Loyalist (American Revolution)
Chesterton Winston Churchill Enoch Powell George Grant Related topics ( show ) Conservatism Distributists Miguelism Vendéens Chouans Legitimism Carlism
Sanfedismo Viva Maria Cristeros Reactionary High Tory Red Tory Loyalist Royalist Veronese Easter Tory corporatism Tory socialism Pink Tory Ultra-Tories
Britannia offers solace and a promise of compensation for her exiled American - born Loyalists . ( Reception of the American Loyalists by Great Britain in the
Year 1783 . Engraving by H. Moses after Benjamin West . ) Loyalists were American colonists who remained loyal to the British Crown during the American
Revolutionary War . At the time they were often called Tories , Royalists , or King 's Men . They were opposed by the Patriots , those who supported the
revolution and called them `` persons inimical to the liberties of America '' . Prominent Loyalists repeatedly assured the British government that many
thousands of loyalists would spring to arms and fight for the crown . The British government acted in expectation of that , especially in the southern campaigns
in 1780 - 81 .
</item 9>

<item 10>
Loyalist (American Revolution)
Martin v. Hunter 's Lessee Maryland Loyalists Battalion Tory Treaty of Paris ( 1783 ) United Empire Loyalist References ( edit ) Jump up ^ Barbara Smith ( 2013
) . The Freedoms We Lost : Consent and Resistance in Revolutionary America . New Press . p. 142 . Jump up ^ Jack P. Greene and J.R. Pole , eds , A Companion to
the American Revolution ( 2004 ) pp. 246 , 399 , 641 -- 2 Jump up ^ Calhoon , `` Loyalism and neutrality '' , p. 235 ; Middlekauff ( 2005 ) pp. 563 -- 564 ;
Thomas B. Allen , Tories : Fighting for the King in America 's First Civil War ( 2010 ) p. xx Jump up ^ Andrews , p. 284 Jump up ^ Jassanoff , ch 1 Jump up ^
Robinson , Charles Walker . Life of Sir John Beverly Robinson , bart. , C.B. , D.C.L. , chief - justice of Upper Canada . 1904 , page 469 .
</item 10>

<item 11>
Loyalist (American Revolution)
Most of the English - speaking settlers had arrived following the British conquest of Canada in 1759 -- 1760 , and were unlikely to support separation from
Britain . The older British colonies , Newfoundland and Nova Scotia ( including what is now New Brunswick ) also remained loyal and contributed military forces
in support of the Crown . In late 1775 the Continental Army sent a force into Quebec , led by General Richard Montgomery and Colonel Benedict Arnold , with the
goal of convincing the residents of Quebec to join the Revolution . Although only a minority of Canadians openly expressed loyalty to King George , about 1,500
militia fought for the King in the Siege of Fort St. Jean . In the region south of Montreal that was occupied by the Continentals , some inhabitants supported
the rebellion and raised two regiments to join the Patriot forces . In Nova Scotia , there were many Yankee settlers originally from New England , and they
generally supported the principles of the revolution . This element was declining in relative numbers and influence due to an influx of recent immigration from
the British isles , and they remained neutral during the war , and the influx was greatest in Halifax .
</item 11>

<item 12>
Loyalist (American Revolution)
George Washington 's Mount Vernon . Jump up ^ `` The Loyalists '' . Jump up ^ Calhoun ( 1973 ) Jump up ^ Georgia Encyclopædia . Jump up ^ Robert M. Calhoon , in
' A companion to the American Revolution ' , ( 2000 ) ; p 235 . Jump up ^ John Adams has sometimes been cited as having claimed , in an 1813 letter , that one -
third of Americans supported the revolution and one - third were against . However , the passage in question actually refers to the French Revolution of 1789 .
Robert D. Marcus ( 1971 ) . The American Scene : Varieties of American History . p. 147 . See also `` Only 1 / 3 of Americans Supported the American Revolution
? '' , by William Marina . 6 - 28 - 2004 . Retrieved on July 14 , 2008 . Jump up ^ Ray Raphael ( 2012 ) . A People 's History of the American Revolution . The
New Press . p. 393 .
</item 12>

<item 13>
Pencil
This method of manufacture , which had been earlier discovered by the Austrian Joseph Hardtmuth , the founder of the Koh - I - Noor in 1790 , remains in use .
In 1802 , the production of graphite leads from graphite and clay was patented by the Koh - I - Noor company in Vienna . In England , pencils continued to be
made from whole sawn graphite . Henry Bessemer 's first successful invention ( 1838 ) was a method of compressing graphite powder into solid graphite thus
allowing the waste from sawing to be reused . The pencil in america Pencil , perhaps made by Henry David Thoreau , in the Concord Museum Pencil manufacturing .
The top sequence shows the old method that required pieces of graphite to be cut to size ; the lower sequence is the new , current method using rods of graphite
and clay . American colonists imported pencils from Europe until after the American Revolution . Benjamin Franklin advertised pencils for sale in his
Pennsylvania Gazette in 1729 , and George Washington used a three - inch pencil when he surveyed the Ohio Territory in 1762 .
</item 13>

<item 14>
Loyalist (American Revolution)
son of a Taunton , MA Patriot , he later served as the Chief Justice of the Bermudas John Lovell , Headmaster of the Boston Latin School Isaac Low ( 1735 --
1791 ) , delegate for New York to the First Continental Congress in 1774 and to New York Provincial Congress and first President of the New York Chamber of
Commerce Gabriel Ludlow , New York merchant George Ludlow , New York judge David Mathews , Princeton University graduate and Mayor of New York City ; subsequent
administrator of Cape Breton , Nova Scotia William McCormick ( 1742 -- 1815 ) , North Carolina merchant Colonel Alexander McKee ( ca . 1735 -- 1799 ) , liaison
between the British and the Shawnees Benjamin Milliken , founder of Ellsworth Maine , mill and ship owner James Moody , Lieutenant , First New Jersey Volunteers
, March 1781 Benjamin Moore ( 1748 -- 1816 ) , Assistant Rector of Trinity Church , New York City whose son Clement composed `` A Visit from St.
</item 14>

<item 15>
Loyalist (American Revolution)
Historian Robert Middlekauff summarized scholarly research on the nature of Loyalist support as follows : The largest number of loyalists were found in the
middle colonies : many tenant farmers of New York supported the king , for example , as did many of the Dutch in the colony and in New Jersey . The Germans in
Pennsylvania tried to stay out of the Revolution , just as many Quakers did , and when that failed , clung to the familiar connection rather than embrace the
new . Highland Scots in the Carolinas , a fair number of Anglican clergy and their parishioners in Connecticut and New York , a few Presbyterians in the
southern colonies , and a large number of the Iroquois Indians stayed loyal to the king . Johnson Hall , seat of Sir John Johnson in the Mohawk Valley New York
City and Long Island were the British military and political base of operations in North America from 1776 to 1783 and had a large concentration of Loyalists ,
many of whom were refugees from other states . According to Calhoon , Loyalists tended to be older and wealthier , but there were also many Loyalists of humble
means .
</item 15>

<item 16>
Loyalist (American Revolution)
A United Empire Loyalist , Draper supported the British . Sir Robert Eden , 1st Baronet , of Maryland ( ca . 1741 -- 1784 ) , Provincial Governor of Maryland
and last Royal Governor of Maryland Samuel Ogden Edison grandfather of Thomas Edison Jacob Ellegood ( 1742 -- 1801 ) , Virginia - born farmer who became a
political figure in early New Brunswick Thomas Fairfax , 6th Lord Fairfax of Cameron ( 1693 -- 1781 ) , of Virginia was the only British peer resident in
Colonial America . David Fanning ( 1755 -- 1825 ) , commander of militia in North Carolina , and later Member of the Legislative Assembly of New Brunswick from
1791 to 1801 Edmund Fanning ( 1739 -- 1818 ) , commanded militia in the War of the Regulation and Loyalist militia in the American Revolution ; later Lieutenant
Governor of Nova Scotia and Saint John 's Island . David Farnsworth ( d .
</item 16>

<item 17>
Loyalist (American Revolution)
David Farnsworth ( d . 1778 ) , British agent hanged for his participation in a plot to undermine the American economy by distributing counterfeit currency
Elizabeth Graeme Fergusson , female Loyalist who wrote poems lamenting her husband 's desertion of her . These poems shared the grief that she and other women
left behind were feeling . William Franklin ( ca . 1730 -- 1813 ) , Governor of New Jersey , son of Benjamin Franklin Rebecca Franks ( 1760 -- 1823 ) ,
prominent member of Loyalist society in Philadelphia , Pennsylvania during the American Revolution Shaddrick Furman , a Virginia free black , was a guide and
information source for British troops . Upon his capture by Patriots , he was beaten and blinded . He received a pension of £ 18 per year for life from the
Loyalist Claims Commission .
</item 17>

<item 18>
Loyalist (American Revolution)
They felt themselves to be weak or threatened within American society and in need of an outside defender such as the British Crown and Parliament . They had
been promised freedom from slavery by the British . They felt that being a part of the British Empire was crucial in terms of commerce and their business
operations . Loyalism and military operations ( edit ) See also : Loyalists fighting in the American Revolution In the opening months of the Revolutionary War ,
the Patriots laid siege to Boston , where most of the British forces were stationed . Elsewhere there were few British troops and the Patriots seized control of
all levels of government , as well as supplies of arms and gunpowder . These actions were not without resistance . Especially in New York , New Jersey , and
parts of North and South Carolina , there was considerable ambivalence about the Patriot cause . Vocal Loyalists , often with the encouragement and assistance
of royal governors , recruited people to their side . In the South Carolina backcountry Loyalist recruitment oustripped that of Patriots .
</item 18>

<item 19>
Loyalist (American Revolution)
Thomas Jones ( 1731 - 1792 ) , Recorder of New York City from 1769 until 1773 and historian who authored History of New York During the Revolutionary War and of
the Leading Events in the Other Colonies at That Period , fleeing to Britain , he died in Hoddesdon , Hertfordshire . Boston King ( ca . 1760 -- 1802 ) , Black
Loyalist , who settled in Nova Scotia and later emigrated to Sierra Leone , where he helped found Freetown and became the first Methodist missionary to African
indigenous people John Lawrence ( 1708 / 9 -- 1791 ) , surveyor who ran the Lawrence Line between East and West Jersey , was jailed , despite his age , for
espousing support of the Crown Elisha Leavitt ( 1714 -- 1790 ) , Hingham , Massachusetts merchant and landowner Nicholas Lechmere , Newport , Rhode Island
Officer of the Customs Sir Egerton Leigh , 1st Baronet ( 1733 -- 1781 ) , South Carolina colonial official Daniel Leonard ( 1740 - 1829 ) , son of a Taunton ,
MA Patriot ,
</item 19>

<item 20>
Loyalist (American Revolution)
`` Rip Van Winkle '' ( 1819 ) , short story by Washington Irving The Spy : a Tale of the Neutral Ground ( 1821 ) , novel by James Fenimore Cooper Oliver Wiswell
( 1940 ) , a novel by Kenneth Roberts The Book of Negroes ( 2007 ) by Lawrence Hill The Fort ( 2010 ) , novel by Bernard Cornwell Notable Loyalists ( edit )
Samuel Adams ( 1730 -- 1810 ) , Vermont physician ; not related to Samuel Adams the Patriot leader in Boston Rev. H. Addison of Maryland was forbidden to ever
live in his home state after the Revolution . Rev. John Agnew ( d . 1812 , New Brunswick ) served a Church of England parish in Suffolk , Virginia . Samuel
Aikens , Land grant dated 2 June 1785 Guysborough , Nova Scotia , Canada Andrew Allen ( 1740 -- 1825 ) , Pennsylvanian Delegate to the Second Continental
Congress Isaac Allen ( d .
</item 20>
=== END ITEM id=da26b4c781aa5fec ===

=== ITEM id=42c5fe77d29dcaaa ===
Gold sentences and facts:
Sentence 0: Christopher Edward Nolan ( ; born 30 July 1970) is an English-American film director, producer, and screenwriter.
  Fact 0.0: Christopher Edward Nolan was born 30 July 1970
  Fact 0.1: Christopher Edward Nolan is English-American
  Fact 0.2: Christopher Edward Nolan is a film director
  Fact 0.3: Christopher Edward Nolan is a producer
  Fact 0.4: Christopher Edward Nolan is a screenwriter
Sentence 1: Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.
  Fact 1.0: Paul Joseph Schrader was born July 22, 1946
  Fact 1.1: Paul Joseph Schrader is an American screenwriter
  Fact 1.2: Paul Joseph Schrader is a film director
  Fact 1.3: Paul Joseph Schrader is a film critic

Retrieved items:
<item 1>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 1>

<item 2>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 2>

<item 3>
David Fincher
David Andrew Leo Fincher (born August 28, 1962) is an American director and producer, notably for films, television series and music videos.

 He was nominated for the Academy Award for Best Director for "The Curious Case of Benjamin Button" (2008) and "The Social Network" (2010).

 For the latter, he won the Golden Globe Award for Best Director and the BAFTA Award for Best Direction.
</item 3>

<item 4>
Blue Collar (film)
Blue Collar is a 1978 American crime drama film directed by Paul Schrader, in his directorial debut.

 It was written by Schrader and his brother Leonard, and stars Richard Pryor, Harvey Keitel and Yaphet Kotto.
</item 4>

<item 5>
The Walker
The Walker is a 2007 American-British drama film written and directed by Paul Schrader.

 It is an independent production and is the latest installment in Schrader's "night workers" series of films, starting with "Taxi Driver" in 1976, followed by
"American Gigolo" in 1980 and "Light Sleeper" in 1992.
</item 5>

<item 6>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 6>

<item 7>
The entries profile filmmakers, producers, performers, and artists: Tim Bedore is a Chicago-born comedian; Rogue One (2016) depicts rebels stealing Death Star
plans; Frederick K. Keller, Peter Guber, Baltasar Kormákur, Steve Rash, Jonathan Kaplan, Kurt Voss, Jim Sharman, Barry Sandler, and Howard Rosenman are
directors or producers. Other highlights include Titan A.E.’s commercial failure; Vito Russo’s documentary; Scott Free’s founding by the
</item 7>

<item 8>
Kathryn Bigelow
Kathryn Ann Bigelow ( ; born November 27, 1951) is an American director, producer, and writer.

 Her films include the vampire Western horror film "Near Dark" (1987), the action crime film "Point Break" (1991), the science fiction action thriller "Strange
Days" (1995), the mystery thriller "The Weight of Water" (2000), the submarine thriller "" (2002), the war film "The Hurt Locker" (2008), the action thriller
war film "Zero Dark Thirty" (2012), the short film "Last Days" (2014), and the period crime drama "Detroit" (2017).

 "The Hurt Locker" won the 2009 Academy Award for Best Picture and the BAFTA Award for Best Film, and was nominated for the 2010 Golden Globe Award for Best
Drama.

 She has also acted as producer and writer for many of her films.
</item 8>

<item 9>
Ridley Scott
Sir Ridley Scott (born 30 November 1937) is an English film director and producer.

 Following his commercial breakthrough with the science-fiction horror film "Alien" (1979), his best known works include the neo-noir dystopian science fiction
film "Blade Runner" (1982), historical drama and Best Picture Oscar winner "Gladiator" (2000), and science fiction film "The Martian" (2015).
</item 9>

<item 10>
Ian Schneider
Ian Schneider (born October 3, 1992), is an independent American film director and screenwriter.
</item 10>

<item 11>
Christopher Nolan
Christopher Edward Nolan ( ; born 30 July 1970) is an English-American film director, producer, and screenwriter.

 He is one of the highest-grossing directors in history, and among the most successful and acclaimed filmmakers of the 21st century.
</item 11>

<item 12>
John Bailey (cinematographer)
John Ira Bailey, A.S.C. (born August 10, 1942) is an American cinematographer and film director best known for his collaborations with directors Paul Schrader,
Lawrence Kasdan, Michael Apted, and Ken Kwapis.

 In August 2017, Bailey was elected President of the Academy of Motion Picture Arts and Sciences for a four-year term.
</item 12>

<item 13>
The entries cover films across action, comedy, romance, horror, and drama. Bruce Willis stars in titles including *Last Man Standing* (a credited *Yojimbo*
remake), *Unbreakable*, *Signs*, and *Die Hard with a Vengeance*. Shyamalan’s *Signs* explores faith and alien encounters; *Unbreakable* launches a superhero
trilogy. Other highlights include *The Whole Nine Yards*, *Striking Distance*, *Mercury Rising
</item 13>

<item 14>
The entries cover filmmakers, artists and films. Takeshi Fukunaga’s debut, *Out of My Hand* (2015), won the LA Film Festival’s top prize and earned an
Independent Spirit nomination. Hou Hsiao-hsien, a Taiwan New Wave auteur, won Venice’s Golden Lion and Cannes’ Best Director award; his films include *The
Assassin*, *Dust in the Wind* and *The Time to Live and the Time to Die*. Cinematographer Mark Lee
</item 14>

<item 15>
Rob Bottin
Robin R. Bottin (born April 1, 1959) is an American special make-up effects creator.

 Known for his collaborations with directors John Carpenter, Paul Verhoeven and David Fincher, Bottin worked with Carpenter on both "The Fog" and "The Thing",
with Verhoeven on "RoboCop", "Total Recall" and "Basic Instinct", and with Fincher on "Se7en" and "Fight Club".

 His other film credits include "Legend", "Innerspace" and "Fear and Loathing in Las Vegas".
</item 15>

<item 16>
Kurt Voss
Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.

 Voss's credits include Will Smith's debut "Where The Day Takes You"; the Justin Theroux, Alyssa Milano and Ice T action film "Below Utopia"; actress Jaime
Pressly's debut feature "", and rock and roll related films including "Down and Out with the Dolls" and "Ghost on The Highway: A Portrait of Jeffrey Lee Pierce
and The Gun Club".
</item 16>

<item 17>
The entries cover diverse films and careers: crime drama *Deadfall* and its *Arsenal* follow-up; *Rogue One*’s rebels stealing Death Star plans; Mel Gibson,
Nicolas Cage, James Garner and Tom Cruise filmographies; Everest disaster drama *Everest*; integration-themed sports films *Remember the Titans* and *McFarland,
USA*; acclaimed *True Grit* and *The Hurt Locker*; espionage film *The Ipcress File*; Vietnam
</item 17>

<item 18>
Steve McQueen (director)
Steven Rodney "Steve" McQueen (born 9 October 1969) is an English film director, producer, screenwriter, and video artist.

 For his 2013 film, "12 Years a Slave", a historical drama adaptation of an 1853 slave narrative memoir, he won an Academy Award, BAFTA Award for Best Film, and
Golden Globe Award for Best Motion Picture – Drama, as a producer, and he also received the award for Best Director from the New York Film Critics Circle.

 McQueen is the first black filmmaker to win an Academy Award for Best Picture.

 McQueen is known for his collaborations with actor Michael Fassbender, who has starred in all three of McQueen's feature films as of 2014.

 McQueen's other feature films are "Hunger" (2008), a historical drama about the 1981 Irish hunger strike, and "Shame" (2011), a drama about an executive
struggling with sex addiction.
</item 18>

<item 19>
Ian Schneider is an independent American director and screenwriter. Mary Sweeney, a longtime David Lynch collaborator, edited and produced *Twin Peaks*, *Lost
Highway*, *The Straight Story* and *Mulholland Drive*; she teaches at USC and chairs Film Independent. Angelo Badalamenti scored Lynch works and won a Grammy.
Brian Ralston, Nancy Schreiber and John Bailey are established composers/cinematographers; Bailey led the Motion Picture Academy. Jon Paul Puno is
</item 19>

<item 20>
Danny Boyle
Danny Boyle (born 20 October 1956) is an English director, producer, screenwriter and theatre director, known for his work on films including "Shallow Grave",
"Trainspotting", "The Beach", "28 Days Later", "Sunshine", "Slumdog Millionaire", "127 Hours", and "Steve Jobs".

 His debut film "Shallow Grave" won the BAFTA Award for Best British Film.

 Boyle's 2008 film "Slumdog Millionaire" was nominated for ten Academy Awards and won eight, including the Academy Award for Best Director.

 He also won the Golden Globe and BAFTA Award for Best Director.

 Boyle was presented with the Extraordinary Contribution to Filmmaking Award at the 2008 Austin Film Festival, where he also introduced that year's AFF Audience
Award Winner "Slumdog Millionaire".
</item 20>
=== END ITEM id=42c5fe77d29dcaaa ===

=== ITEM id=84410eb3e622cf84 ===
Gold sentences and facts:
Sentence 0: On the November 19 , 1999 , episode of Millionaire , Carpenter proceeded to advance to the million - dollar question without using any lifelines . He then used his Phone - A-Friend to call his father not for help , but rather to tell him he was going to win the game . Carpenter answered the question correctly and became the show 's first millionaire . His win gave him national recognition and led to multiple talk show appearances , as well as reappearances on Millionaire itself .
  Fact 0.0: On the November 19, 1999 episode of Millionaire, Carpenter advanced to the million-dollar question.
  Fact 0.1: Carpenter advanced to the million-dollar question without using any lifelines.
  Fact 0.2: Carpenter used Phone-A-Friend to call his father.
  Fact 0.3: Carpenter did not call his father for help with the question.
  Fact 0.4: Carpenter called his father to tell him he was going to win the game.
  Fact 0.5: Carpenter answered the million-dollar question correctly.
  Fact 0.6: Carpenter became the show's first millionaire.
  Fact 0.7: Carpenter's win gave him national recognition.
  Fact 0.8: Carpenter's win led to multiple talk show appearances.
  Fact 0.9: Carpenter's win led to reappearances on Millionaire itself.

Retrieved items:
<item 1>
Frank Abagnale Jr. cons millions through impersonations as a Pan Am pilot, doctor, and prosecutor before age 19, while FBI agent Carl Hanratty pursues him; they
ultimately become close friends. Frank’s family is troubled by his parents’ divorce and his father’s financial ruin. He later marries Brenda Strong. The credits
say Frank is happily married, has three sons, lives in the Midwest, and earns millions helping catch forgers and design unforgeable checks. Leonardo Di
</item 1>

<item 2>
John Carpenter (game show contestant)
John Carpenter ( game show contestant ) - wikipedia John Carpenter ( game show contestant ) Jump to : navigation , search John Carpenter 1968 ( age 48 -- 49 )
Education Rutgers University Occupation IRS agent Known for First top prize winner on Who Wants to Be a Millionaire Home town Northampton , Massachusetts John
Carpenter ( born c. 1968 ) is an American game show contestant and IRS agent . He is best known for becoming the first top prize winner on the United States
version of Who Wants to Be a Millionaire . He held the record for the largest single win in United States game show history , until it was broken by Rahim
Oberholtzer who won $1.12 million on another U.S. quiz show , Twenty One . Carpenter was also the first top prize winner among all international versions of the
Who Wants to Be a Millionaire ? series . On the November 19 , 1999 , episode of Millionaire , Carpenter proceeded to advance to the million - dollar question
without using any lifelines . He then used his Phone - A-Friend to call his father not for help , but rather to tell him he was going to win the game .
</item 2>

<item 3>
John Carpenter (game show contestant)
, 15 Years After It Premiered '' . Huffington Post . Archived from the original on August 22 , 2015 . Retrieved July 9 , 2015 . Jump up ^ de Moraes , Lisa (
November 23 , 1999 ) . `` Drab ' Millionaire ' Winner Emerges as a Media Animal '' . The Washington Post . p . C07 . Jump up ^ Moore , Frazier ( January 6 ,
2001 ) . `` Wizard of ' Oz ' lives with permanent reminder of gritty show '' . The San Diego Union Tribune . p . E6 . Jump up ^ `` Matching Wits with the
Million - Dollar Mind : The World ; s Hardest Trivia Quizzes from America 's First Quiz Show Millionaire '' . The Book Depository . Archived from the original
on October 25 , 2015 . Retrieved October 24 , 2015 . Jump up ^ Deggans , Eric ( May 12 , 2000 ) . `` Miami ' Millionaire ' gets 2nd shot at final answer '' .
St.
</item 3>

<item 4>
John Carpenter (game show contestant)
He later participated as part of the Mob on NBC 's 1 vs. 100 on October 27 , 2006 , and as a contestant on the Game Show Network game show Grand Slam .
Carpenter appeared on the August 16 , 2009 episode of Millionaire in prime time for its tenth anniversary . In the audience with him were his father , his wife
, and his son . Additionally , he was also the first expert in the `` Ask the Expert '' lifeline for the eighth season of the syndicated series . See also (
edit ) Biography portal List of Who Wants to Be a Millionaire ? top prize winners References ( edit ) Jump up ^ `` Millionaire Makeovers ! '' . People . Vol. 54
no . 20 . Time Inc . November 13 , 2000 . Archived from the original on September 11 , 2015 . Retrieved July 8 , 2015 . Jump up ^ Petrozello , Donna ( February
3 , 2000 ) . `` Million - plu $ reply an educated guess '' . New York Daily News . p. 101 .
</item 4>

<item 5>
Catch Me If You Can
Soon , Frank 's cons increase and he even impersonates an airline pilot . He forges Pan Am payroll checks and succeeds in stealing over $2.8 million . Meanwhile
, Carl Hanratty , an FBI bank fraud agent , begins tracking Frank . Carl and Frank meet at a hotel , where Frank convinces Carl his name is Barry Allen of the
Secret Service , and that he was also after the fraud . Frank leaves , Carl angrily realizing a minute too late that he has been fooled . Later , at Christmas ,
Carl is still at work when Frank calls him , attempting to apologize for duping Carl . Carl rejects his apology and tells him he will soon be caught , but
laughs when he realizes Frank actually called him because he has no one else to talk to . Frank hangs up , and Carl continues to investigate , suddenly
realizing ( thanks to a waiter ) that the name `` Barry Allen '' is from the Flash comic books and that Frank is actually a teenager . Frank , meanwhile , has
expanded his con to include the identities of a doctor and lawyer . While playing Dr. Frank Conners , he falls in love with Brenda .
</item 5>

<item 6>
John Carpenter, an IRS agent from Northampton, Massachusetts, graduated from Rutgers in 1990. On November 19, 1999, at age 31, he became the first U.S. and
worldwide *Who Wants to Be a Millionaire?* contestant to win the top prize, reaching the $1 million question without using lifelines. He called his father only
to announce he knew the answer. A Champions Edition appearance in 2000 added $250,000, bringing his total
</item 6>

<item 7>
Teenage con artist Frank Abagnale impersonates a Pan Am pilot, doctor, and lawyer, forging checks and stealing over $2.8 million. FBI agent Carl Hanratty
pursues him, gradually realizing Frank is a lonely teenager. Frank falls for Brenda, narrowly escapes arrest at their engagement party, and flees to Europe,
where Carl eventually finds him in France. After learning his father has died, Frank escapes briefly, then surrenders and is imprisoned. Carl secures his
release
</item 7>

<item 8>
John Carpenter (game show contestant)
The show within the show is hosted by Gordon Elliott , with Eartha Kitt and Didi Conn appearing as celebrity participants . With Rod L. Evans , Carpenter
co-authored a trivia book titled Matching Wits With the Million - Dollar Mind : The World 's Hardest Trivia Quizzes From America 's First Quiz Show Millionaire
. The book was published by Berkley Books in 2002 . Other game show appearances ( edit ) In 2000 , Carpenter appeared in the Who Wants to Be a Millionaire
Champions Edition , in which previous contestants who won $250,000 -- $1,000,000 played again , with half of their additional winnings from the Champions
Edition going to a charity of their choice . Carpenter won $250,000 , bringing his total Millionaire winnings to $1,250,000 . In 2004 , Carpenter participated
in Super Millionaire , as one of the `` Three Wise Men '' on the episode during which Robert `` Bob - O '' Essig won $1,000,000 . He later participated as part
of the Mob on NBC 's 1 vs.
</item 8>

<item 9>
Catch Me If You Can
Frank assumes he is lying at first , but Carl promises Frank he would never lie to him , and Carl takes him outside , where the French police escort him to
prison . The scene then flashes forward to a plane returning Frank home from prison , where Carl informs him that his father has died . Grief - stricken , Frank
escapes from the plane and goes back to his old house , where he finds his mother with the man she left his father for , as well as a girl who Frank realizes is
his half - sister . Frank gives himself up and is sentenced to 12 years in prison , getting visits from time to time from Carl . When Frank points out how one
of the checks Carl is carrying as evidence is fake , Carl convinces the FBI to offer Frank a deal by which he can live out the remainder of his sentence working
for the bank fraud department of the FBI , which Frank accepts . While working at the FBI , Frank misses the thrill of the chase and even attempts to fly as an
airline pilot again . He is cornered by Carl , who insists that Frank will return to the FBI job since no one is chasing him .
</item 9>

<item 10>
John Carpenter (game show contestant)
The $1 million question was , `` Which of these U.S. Presidents appeared on the television series ' Laugh - In ' ? '' , with the choices being A ) Lyndon
Johnson , B) Richard Nixon , C ) Jimmy Carter , and D ) Gerald Ford . Carpenter used his Phone - A-Friend lifeline to call his father not for help , but rather
to inform him that he knew the answer . Carpenter later explained , `` I thought I 'd look so cocky if I did n't use any lifelines , so I faked it . '' With his
win , Carpenter became the first contestant in the worldwide Millionaire franchise to win the show 's top prize . He said that the only question that had
flustered him was one which asked for the location of the Gunfight at the O.K. Corral . Carpenter eventually remembered that the film Tombstone included the
gunfight , and he replied correctly with the answer ' Tombstone , Arizona ' . While taking a vacation after his win , Carpenter considered quitting his job with
the IRS , but eventually decided against it .
</item 10>

<item 11>
John Carpenter (game show contestant)
Carpenter answered the question correctly and became the show 's first millionaire . His win gave him national recognition and led to multiple talk show
appearances , as well as reappearances on Millionaire itself . Contents ( hide ) 1 Career and family 2 Who Wants to Be a Millionaire 3 Later work 3.1 Other game
show appearances 4 See also 5 References 6 External links Career and family ( edit ) Carpenter is from Northampton , Massachusetts . His father , Tom , worked
as a computer program analyst for the Department of Veterans Affairs , while his mother , Gail , served as an administrative assistant for the Massachusetts
Audubon Society . In 1986 , he enrolled at Rutgers University and graduated in 1990 with a degree in economics . In January 1991 , he joined the Internal
Revenue Service after completing government exams and tests . In November 1996 , Carpenter met his future wife , Deborah , who was studying for a master 's
degree at Southern Connecticut State University and worked as a manager of a Fleet Bank branch in New Haven . They married in August 1998 .
</item 11>

<item 12>
John Carpenter (game show contestant)
Retrieved September 6 , 2009 . ^ Jump up to : `` Who Wants to Be a Millionaire '' . Gameshow Hall of Fame . GSN . January 21 , 2007 . ^ Jump up to : Vigoda ,
Arlene ( November 22 , 1999 ) . `` Million - dollar winner untaxed by celebrity '' . USA Today . Gannett Company . p. 1D . Jump up ^ `` Taxman scoops a million
'' . BBC News . November 21 , 1999 . Archived from the original on June 21 , 2015 . Retrieved August 1 , 2014 . Jump up ^ Davis , Kristin ( November 2000 ) . ``
I 'm Rich ! ( Now what ? ) '' . Kiplinger 's Personal Finance . pp. 93 -- 94 . ^ Jump up to : Duca , Lauren ( August 15 , 2014 ) . `` The Final Answer On Who
Wants To Be A Millionaire ? , 15 Years After It Premiered '' .
</item 12>

<item 13>
John Carpenter (game show contestant)
`` Miami ' Millionaire ' gets 2nd shot at final answer '' . St. Petersburg Times . Archived from the original on April 5 , 2008 . Retrieved October 9 , 2014 .
Jump up ^ Bracht , Mel ( May 26 , 2000 ) . `` Money is n't the root of happiness : Tulsan has more fun in 2nd Millionaire gig '' . NewsOK . Oklahoma Publishing
Company . Archived from the original on March 13 , 2017 . Retrieved October 9 , 2014 . Jump up ^ Super Millionaire . Season 1 . Episode 2 . February 23 , 2004 .
ABC . Jump up ^ 1 vs. 100 . Season 1 . Episode 3 . October 27 , 2006 . NBC . Jump up ^ Owen , Rob ( August 2 , 2007 ) . `` Dennis Miller rallies around game
show all - stars '' . Pittsburgh Post-Gazette . p . WE - 33 .
</item 13>

<item 14>
John Carpenter (game show contestant)
He explained to Kiplinger 's Personal Finance that `` after the taxes , it 's not change - your - life kind of money if you want to eat every day . '' Carpenter
also described the fame as having a bigger impact on his life than the money , later stating : `` The money does n't change your life . What happens afterwards
might . '' Later work ( edit ) Shortly after winning on Millionaire , Carpenter played himself in a Saturday Night Live skit . Donald Trump , played by Darrell
Hammond , announced that Carpenter would be his running - mate in the presidential election . Afterward , Carpenter pretended to call his father , then shouted
, `` Live from New York , it 's Saturday Night ! '' Carpenter also appeared on Good Morning America , Oprah Winfrey Show , Live with Regis and Kathie Lee , and
Late Show with David Letterman . Carpenter appeared as himself in the second half of the fourth season of Oz . He plays a contestant in a fictional TV game show
called Up Your Ante that the prisoners in Em City are watching .
</item 14>

<item 15>
John Carpenter (game show contestant)
They married in August 1998 . At the time of his appearance on Millionaire , he was 31 years old . When he revealed his profession as an IRS officer on
Millionaire , Carpenter was playfully booed by the audience . Who Wants to Be a Millionaire ( edit ) $1 million ( 15 of 15 ) - no time limit Which of these U.S.
Presidents appeared on the television series `` Laugh - In '' ? A : Lyndon Johnson B : Richard Nixon C : Jimmy Carter D: Gerald Ford Carpenter was originally
uninterested in Millionaire but eventually tuned in one night after dinner while having friends over at his house . When he found the show 's higher - tier
questions to not be , in his words , `` any more difficult '' than the lower - tier ones , he decided to call in to the show 's hotline for a chance to become a
contestant . Carpenter answered all of the hotline questions correctly and was on the show within two days . Host Regis Philbin described Carpenter as having ``
cruised right through those first fourteen questions , '' he had proceeded to reach the final question without using any of his lifelines .
</item 15>

<item 16>
John Carpenter (game show contestant)
New York Daily News . p. 101 . ^ Jump up to : Jerome , Jim ( December 6 , 1999 ) . `` Many Happy Returns '' . People . Vol. 52 no . 22 . Time Inc . Archived
from the original on September 30 , 2015 . Retrieved July 7 , 2015 . ^ Jump up to : Rosenthal , Phil ( November 20 , 1999 ) . `` Contestant wins $1 million '' .
Chicago Sun Times . p. 30 . Jump up ^ Taylor , Frances Grandy ( November 20 , 1999 ) . `` Final answer ? Quiz show : a million to 1 taxman '' . Hartford Courant
. p . A1 . Jump up ^ Bianculli , David ( November 22 , 1999 ) . `` Cool million makes red - hot TV '' . New York Daily News . Archived from the original on
September 11 , 2009 . Retrieved September 6 , 2009 .
</item 16>

<item 17>
John Carpenter (game show contestant)
Pittsburgh Post-Gazette . p . WE - 33 . Jump up ^ Grosvenor , Carrie ( July 27 , 2009 ) . `` Millionaire Experts , Former Contestants Announced '' . About.com .
About Entertainment . Archived from the original on August 2 , 2009 . Retrieved May 2 , 2014 . Jump up ^ Who Wants to Be a Millionaire : 10th Anniversary
Celebration . Episode 6 . August 16 , 2009 . ABC . Jump up ^ Who Wants to Be a Millionaire . Season 8 . Episode 1 . September 7 , 2009 . Syndicated . External
links ( edit ) John Carpenter on IMDb Honorary titles Preceded by First Millionaire Top prize winner on Who Wants to Be a Millionaire ( U.S. )
</item 17>

<item 18>
Santa Claus
Monopoly Bruce Wayne Tony Stark Prince Abakaliki of Nigeria Thurston Howell III Willy Wonka Lucius Malfoy Tony Montana Lara Croft Mario 2007 Scrooge McDuck Ming
the Merciless Richie Rich Mom Jed Clampett C. Montgomery Burns Carter Pewterschmidt Bruce Wayne Thurston Howell III Tony Stark Fake Steve Jobs Gomez Addams
Willy Wonka Lucius Malfoy Princess Peach 2008 Uncle Sam Scrooge McDuck Richie Rich Gordon Gekko Jabba the Hutt Ebenezer Scrooge Tony Stark Thurston Howell III
Bruce Wayne Adrian Veidt Jed Clampett Artemis Fowl II C. Montgomery Burns Lara Croft Mr. Monopoly Carlisle Cullen Scrooge McDuck Richie Rich Tony Stark Jed
Clampett Adrian Veidt Bruce Wayne Tooth fairy Thurston Howell III Sir Topham Hatt Artemis Fowl II C. Montgomery Burns Chuck Bass Jay Gatsby Lucille Bluth 2011
Scrooge McDuck Carlisle Cullen Artemis Fowl II Richie Rich Jed Clampett Tony Stark Smaug Bruce Wayne Mr.
</item 18>

<item 19>
After appalled by Mason and Chase’s behavior, Alex chooses neither and breaks up with Mason. In “Misfortune at the Beach,” the Russo family encounters Zelzar, a
wizard fortune-telling machine. Alex ignores his warning and receives the ominous fortune, “Say good-bye to your life,” then narrowly escapes several dangerous
situations. The kids bargain to free Zelzar for a beach day, but he can only pass her fortune on. A little girl receives it—then wins a million
</item 19>

<item 20>
Catch Me If You Can
However , Abagnale praised the idea . `` Even though I did n't see my dad again , every night after living a brilliant day and meeting many women , and making
much money , I 'd come back alone to a hotel room and I would just think of my mom and dad and fantasize about getting them back together again , and cry . It
's the justification of a fantasy . '' In the shooting script the character was referred to as Joseph Shea , but was changed to Carl Hanratty for unknown
reasons . Themes ( edit ) Catch Me if You Can deals with themes of broken homes and troubled childhoods . Spielberg 's parents divorced when he was a teenager ,
similar to Frank Abagnale 's situation . In the film , Carl Hanratty is also divorced from his wife , who lives with their daughter in Chicago . `` Some of my
films have had to do with broken homes and people on the run from their sad pasts '' , Spielberg stated . `` But there are those strands that got me to say :
you know , there 's something also about me that I can say through the telling of this kind of lighthearted story '' .
</item 20>
=== END ITEM id=84410eb3e622cf84 ===
