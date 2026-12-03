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

This file has 1 items.

=== ITEM id=e4ca00522f4572dd ===
Gold sentences and facts:
Sentence 0: Liberia has a long, rich history in textile arts and quilting, as the settlers brought with them their sewing and quilting skills. Liberia hosted National Fairs in 1857 and 1858 in which prizes were awarded for various needle arts. One of the most well-known Liberian quilters was Martha Ann Ricks, who presented a quilt featuring the famed Liberian coffee tree to Queen Victoria in 1892. When President Ellen Johnson Sirleaf moved into the Executive Mansion, she reportedly had a Liberian-made quilt installed in her presidential office.
  Fact 0.0: Liberia has a long, rich history in textile arts and quilting.
  Fact 0.1: The settlers brought their sewing and quilting skills with them to Liberia.
  Fact 0.2: Liberia hosted National Fairs in 1857 and 1858.
  Fact 0.3: Prizes were awarded for various needle arts at the National Fairs.
  Fact 0.4: Martha Ann Ricks was one of the most well-known Liberian quilters.
  Fact 0.5: Martha Ann Ricks presented a quilt featuring the famed Liberian coffee tree to Queen Victoria in 1892.
  Fact 0.6: President Ellen Johnson Sirleaf reportedly had a Liberian-made quilt installed in her presidential office when she moved into the Executive Mansion.
Sentence 1: Widowed in 1861, the grief-stricken Queen withdrew from public life and left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House. For many years the palace was seldom used, even neglected. In 1864, a note was found pinned to the fence of Buckingham Palace, saying: "These commanding premises to be let or sold, in consequence of the late occupant's declining business." Eventually, public opinion forced the Queen to return to London, though even then she preferred to live elsewhere whenever possible. Court functions were still held at Windsor Castle, presided over by the sombre Queen habitually dressed in mourning black, while Buckingham Palace remained shuttered for most of the year.
  Fact 1.0: Widowed in 1861, the Queen withdrew from public life.
  Fact 1.1: The grief-stricken Queen left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House.
  Fact 1.2: For many years the palace was seldom used, even neglected.
  Fact 1.3: In 1864, a note was found pinned to the fence of Buckingham Palace.
  Fact 1.4: The note said: 'These commanding premises to be let or sold, in consequence of the late occupant's declining business.'
  Fact 1.5: Eventually, public opinion forced the Queen to return to London.
  Fact 1.6: Even after returning, the Queen preferred to live elsewhere whenever possible.
  Fact 1.7: Court functions were still held at Windsor Castle.
  Fact 1.8: Court functions were presided over by the sombre Queen, who habitually dressed in mourning black.
  Fact 1.9: Buckingham Palace remained shuttered for most of the year.

Retrieved items:
<item 1>
Cammie King
Eleanore Cammack ``Cammie ''King (August 5, 1934 -- September 1, 2010) was an American child actress. She is best known for her portrayal of`` Bonnie Blue
Butler'' in Gone with the Wind (1939). She also provided the voice for the doe ``Faline ''as a fawn in the animated Disney film, Bambi (1942).
</item 1>

<item 2>
George VI
Albert assumed the regnal name "George VI" to emphasise continuity with his father and restore confidence in the monarchy. The beginning of George VI's reign
was taken up by questions surrounding his predecessor and brother, whose titles, style and position were uncertain. He had been introduced as "His Royal
Highness Prince Edward" for the abdication broadcast, but George VI felt that by abdicating and renouncing the succession Edward had lost the right to bear
royal titles, including "Royal Highness". In settling the issue, George's first act as king was to confer upon his brother the title and style "His Royal
Highness The Duke of Windsor", but the Letters Patent creating the dukedom prevented any wife or children from bearing royal styles. George VI was also forced
to buy from Edward the royal residences of Balmoral Castle and Sandringham House, as these were private properties and did not pass to George VI automatically.
Three days after his accession, on his 41st birthday, he invested his wife, the new queen consort, with the Order of the Garter.
</item 2>

<item 3>
Thomas Tudor Tucker
Thomas Tudor Tucker (June 25, 1745 – May 2, 1828) was a Bermuda-born American physician and politician representing Charleston, South Carolina. He was elected
from South Carolina in both the Continental Congress and the U.S. House. He later was appointed as Treasurer of the United States and served from 1801 to his
death in 1828, establishing a record as the longest-serving Treasurer.
</item 3>

<item 4>
Westminster Abbey
Since the coronation of William the Conqueror in 1066, all coronations of English and British monarchs have been in Westminster Abbey. There have been at least
16 royal weddings at the abbey since 1100. Two were of reigning monarchs (Henry I and Richard II), although, before 1919, there had been none for some 500
years.
</item 4>

<item 5>
Queen Victoria
Through Victoria's reign, the gradual establishment of a modern constitutional monarchy in Britain continued. Reforms of the voting system increased the power
of the House of Commons at the expense of the House of Lords and the monarch. In 1867, Walter Bagehot wrote that the monarch only retained "the right to be
consulted, the right to encourage, and the right to warn". As Victoria's monarchy became more symbolic than political, it placed a strong emphasis on morality
and family values, in contrast to the sexual, financial and personal scandals that had been associated with previous members of the House of Hanover and which
had discredited the monarchy. The concept of the "family monarchy", with which the burgeoning middle classes could identify, was solidified.
</item 5>

<item 6>
Queen Victoria
In 1839, Melbourne resigned after Radicals and Tories (both of whom Victoria detested) voted against a bill to suspend the constitution of Jamaica. The bill
removed political power from plantation owners who were resisting measures associated with the abolition of slavery. The Queen commissioned a Tory, Sir Robert
Peel, to form a new ministry. At the time, it was customary for the prime minister to appoint members of the Royal Household, who were usually his political
allies and their spouses. Many of the Queen's ladies of the bedchamber were wives of Whigs, and Peel expected to replace them with wives of Tories. In what
became known as the bedchamber crisis, Victoria, advised by Melbourne, objected to their removal. Peel refused to govern under the restrictions imposed by the
Queen, and consequently resigned his commission, allowing Melbourne to return to office.
</item 6>

<item 7>
Woodchuck Lodge
Woodchuck Lodge, also known as John Burroughs Memorial State Historic Site is in Roxbury in the western Catskills of Delaware County, New York, was a summertime
home of naturalist John Burroughs. He is buried here, at the foot of a rock on which he played as a child. From the gravesite one has a panoramic view of
mountains.
</item 7>

<item 8>
Buckingham Palace
Widowed in 1861, the grief-stricken Queen withdrew from public life and left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House. For
many years the palace was seldom used, even neglected. In 1864, a note was found pinned to the fence of Buckingham Palace, saying: "These commanding premises to
be let or sold, in consequence of the late occupant's declining business." Eventually, public opinion forced the Queen to return to London, though even then she
preferred to live elsewhere whenever possible. Court functions were still held at Windsor Castle, presided over by the sombre Queen habitually dressed in
mourning black, while Buckingham Palace remained shuttered for most of the year.
</item 8>

<item 9>
History of coffee
The origin and history of coffee dates back to the 10th century, and possibly earlier with a number of reports and legends surrounding its first use. The native
(undomesticated) origin of coffee is thought to have been Ethiopia. The earliest substantiated evidence of either coffee drinking or knowledge of the coffee
tree is from the 15th century, in the Sufi monasteries of Yemen. By the 16th century, it had reached the rest of the Middle East, South India (Coorg), Persia,
Turkey, Horn of Africa, and northern Africa. Coffee then spread to the Balkans, Italy and to the rest of Europe, to South East Asia and then to America.
</item 9>

<item 10>
Battle of the Saintes
The Battle of the Saintes (known to the French as the Bataille de la Dominique), or Battle of Dominica, was an important naval battle in the Caribbean between
the British and the French that took place 9 April 1782 – 12 April 1782, during the American Revolutionary War. The British fleet under Admiral Sir George
Rodney defeated a French fleet under the Comte de Grasse, forcing the French and Spanish to abandon a planned invasion of Jamaica.
</item 10>

<item 11>
HMS Victory
Once the ship's frame had been built, it was normal to cover it up and leave it for several months to allow the wood to dry out or ``season ''. The end of the
Seven Years' War meant that Victory remained in this condition for nearly three years, which helped her subsequent longevity. Work restarted in autumn 1763 and
she was launched on 7 May 1765, having cost £63,176 and 3 shillings, the equivalent of £7.79 million today. Around 6,000 trees were used in her construction, of
which 90% were oak and the remainder elm, pine and fir, together with a small quantity of lignum vitae.
</item 11>

<item 12>
Buckingham Palace
When paying a state visit to Britain, foreign heads of state are usually entertained by the Queen at Buckingham Palace. They are allocated a large suite of
rooms known as the Belgian Suite, situated at the foot of the Minister's Staircase, on the ground floor of the north-facing Garden Wing. The rooms of the suite
are linked by narrow corridors, one of them is given extra height and perspective by saucer domes designed by Nash in the style of Soane. A second corridor in
the suite has Gothic influenced cross over vaulting. The Belgian Rooms themselves were decorated in their present style and named after Prince Albert's uncle
Léopold I, first King of the Belgians. In 1936, the suite briefly became the private apartments of the palace when they were occupied by King Edward VIII.
</item 12>

<item 13>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 13>

<item 14>
Treebeard
The Ents at the Entmoot decline Merry and Pippin's request for help. Treebeard is carrying the Hobbits through Fangorn Forest when Pippin gets an idea: he asks
Treebeard to carry them toward Isengard, because that is the ``last place ''Saruman would look for them. When Treebeard gets close to the forest's edge, he sees
the devastation wrought by Saruman's Orcs. The trees have all been hacked down to serve as fuel for Saruman's war machines. In anger, Treebeard summons the
other Ents, who emerge from the forest. They attack Isengard and flood it. Treebeard, in addition, sends the Huorns to attack Saruman's Orcs as they retreated
from Helm's Deep. In a deleted scene, Treebeard mentions to the hobbits about the Entwives and how they literally were lost. He also rescues them from a tree
that holds them captive (similar to a scene in the novel of The Fellowship of the Ring, with Tom Bombadil).
</item 14>

<item 15>
Elizabeth II
Elizabeth II (Elizabeth Alexandra Mary; born 21 April 1926) has been Queen of the United Kingdom, Canada, Australia, and New Zealand since 6 February 1952.
Additionally, she is Head of the Commonwealth and Queen of 12 countries that have become independent since her accession: Jamaica, Barbados, the Bahamas,
Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.
</item 15>

<item 16>
University of Buckingham
The University of Buckingham (UB) is a non-profit, private university in the UK and the oldest of the country's five private universities. It is located in
Buckingham, England, and was founded as the University College at Buckingham (UCB) in 1973, admitting its first students in 1976. It was granted university
status by royal charter in 1983. Buckingham offers bachelor's degrees, master's degrees and doctoral degrees through five "schools" (or faculties) of study.
</item 16>

<item 17>
Siege of Boston
In November 1775, Washington sent the 25 - year - old bookseller - turned - soldier Henry Knox to bring to Boston the heavy artillery that had been captured at
Fort Ticonderoga. In a technically complex and demanding operation, Knox brought many cannons to the Boston area by January 1776. In March 1776, these artillery
fortified Dorchester Heights (which overlooked Boston and its harbor), thereby threatening the British supply lifeline. The British commander William Howe saw
the British position as indefensible and withdrew the British forces in Boston to the British stronghold at Halifax, Nova Scotia, on March 17 (celebrated today
as Evacuation Day).
</item 17>

<item 18>
Mary, Princess Royal and Countess of Harewood
Mary, Princess Royal and Countess of Harewood (Victoria Alexandra Alice Mary; 25 April 1897 – 28 March 1965) was a member of the British royal family. She was
the third child and only daughter of King George V and Queen Mary and was born during the reign of Queen Victoria, her great-grandmother. Mary was the paternal
aunt of the current British monarch, Queen Elizabeth II. Her education started at home. World War I brought Mary out of seclusion as she launched a charity
campaign to support British troops and sailors. She eventually became a nurse. Mary married Viscount Lascelles (later the Earl of Harewood) in 1922. She was an
avid collector of jewellery.
</item 18>

<item 19>
British Empire
The Caribbean initially provided England's most important and lucrative colonies, but not before several attempts at colonisation failed. An attempt to
establish a colony in Guiana in 1604 lasted only two years, and failed in its main objective to find gold deposits. Colonies in St Lucia (1605) and Grenada
(1609) also rapidly folded, but settlements were successfully established in St. Kitts (1624), Barbados (1627) and Nevis (1628). The colonies soon adopted the
system of sugar plantations successfully used by the Portuguese in Brazil, which depended on slave labour, and—at first—Dutch ships, to sell the slaves and buy
the sugar. To ensure that the increasingly healthy profits of this trade remained in English hands, Parliament decreed in 1651 that only English ships would be
able to ply their trade in English colonies. This led to hostilities with the United Dutch Provinces—a series of Anglo-Dutch Wars—which would eventually
strengthen England's position in the Americas at the expense of the Dutch. In 1655, England annexed the island of Jamaica from the Spanish, and in 1666
succeeded in colonising the Bahamas.
</item 19>

<item 20>
Queen Victoria
In 1853, Victoria gave birth to her eighth child, Leopold, with the aid of the new anaesthetic, chloroform. Victoria was so impressed by the relief it gave from
the pain of childbirth that she used it again in 1857 at the birth of her ninth and final child, Beatrice, despite opposition from members of the clergy, who
considered it against biblical teaching, and members of the medical profession, who thought it dangerous. Victoria may have suffered from post-natal depression
after many of her pregnancies. Letters from Albert to Victoria intermittently complain of her loss of self-control. For example, about a month after Leopold's
birth Albert complained in a letter to Victoria about her "continuance of hysterics" over a "miserable trifle".
</item 20>

<item 21>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 21>

<item 22>
Queen Victoria
At the start of her reign Victoria was popular, but her reputation suffered in an 1839 court intrigue when one of her mother's ladies-in-waiting, Lady Flora
Hastings, developed an abdominal growth that was widely rumoured to be an out-of-wedlock pregnancy by Sir John Conroy. Victoria believed the rumours. She hated
Conroy, and despised "that odious Lady Flora", because she had conspired with Conroy and the Duchess of Kent in the Kensington System. At first, Lady Flora
refused to submit to a naked medical examination, until in mid-February she eventually agreed, and was found to be a virgin. Conroy, the Hastings family and the
opposition Tories organised a press campaign implicating the Queen in the spreading of false rumours about Lady Flora. When Lady Flora died in July, the
post-mortem revealed a large tumour on her liver that had distended her abdomen. At public appearances, Victoria was hissed and jeered as "Mrs. Melbourne".
</item 22>

<item 23>
Xen Coffee
Xen Coffee is an independent siphon coffee bar in Hong Kong. Xen Coffee's first coffee shop was in Quarry Bay. Xen Coffee serves highly selective coffee
varieties from Africa, Indonesia, Central and South Americas. Xen Coffee was awarded Best Fair Trade Cafe in Hong Kong for its effort as a pioneer in promoting
Fair Trade products like chocolate from Ghana, organic coffee from Ethiopian Yirgacheffe and the rainforest of Guatemala in Hong Kong. "Time Out" magazine (Hong
Kong edition) has selected Xen Coffee as one of Hong Kong's 20 Best Coffee Spots. Xen Coffee has also been covered in "My Coffee Guide" written by Moses Chan, a
coffee geek and celebrity in Hong Kong. Helen Chow, the head Siphonist of Xen Coffee was awarded the title of World Siphonist by the Specialty Coffee
Association of Japan (SCAJ) to honor her achievement as second runner-up in the World Siphonist Championship (WSC) 2010.
</item 23>

<item 24>
Queen Victoria
Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in
Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed
inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African
war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but
sadness & horrors of one kind & another."
</item 24>

<item 25>
Lady Arbella Stuart
Lady Arbella Stuart (1575 – 25 September 1615) (or Arabella, or Stewart) was an English noblewoman who was considered a possible successor to Queen Elizabeth I
of England.
</item 25>

<item 26>
Kentucky Tavern
Kentucky Tavern is a brand of straight bourbon whiskey produced by the Sazerac Company at the Barton Distillery located in Bardstown, Kentucky, who acquired the
brand from United Distillers in 1995. The brand was originally produced and owned by the R. Monarch Distillery (RD #24, 2nd Dist.) of Owensboro, Kentucky, which
entered bankruptcy in 1898 and was purchased by James Thompson in 1901 who renamed the company Glenmore Distillery Company with locations in Owensboro and
Louisville, Kentucky. In 1903 The Kentucky Tavern trademark was first registered. Glenmore proved a successful and durable company, its main brand being
Kentucky Tavern. It is usually produced as an 80 proof liquor, although a 100 proof is also available.
</item 26>

<item 27>
Westminster Abbey
The abbey was restored to the Benedictines under the Catholic Mary I of England, but they were again ejected under Elizabeth I in 1559. In 1560, Elizabeth
re-established Westminster as a "Royal Peculiar" – a church of the Church of England responsible directly to the Sovereign, rather than to a diocesan bishop –
and made it the Collegiate Church of St Peter (that is, a non-cathedral church with an attached chapter of canons, headed by a dean.) The last of Mary's abbots
was made the first dean.
</item 27>

<item 28>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 28>

<item 29>
Princess Louise Margaret of Prussia
Princess Louise Margaret of Prussia (Louise Margaret Alexandra Victoria Agnes; later Duchess of Connaught and Strathearn; 25 July 1860 – 14 March 1917) was a
German princess, and later a member of the British Royal Family, the wife of Prince Arthur, Duke of Connaught and Strathearn. She also served as the Viceregal
Consort of Canada, when her husband served as the Governor General of Canada from 1911 to 1916. King Carl XVI Gustaf of Sweden and Queens Margrethe II of
Denmark and Anne-Marie of Greece are among her great-grandchildren.
</item 29>

<item 30>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 30>

<item 31>
Great Britain
After the Anglo - Saxon period, Britain was used as a historical term only. Geoffrey of Monmouth in his pseudohistorical Historia Regum Britanniae (c. 1136)
refers to the island as Britannia major (``Greater Britain ''), to distinguish it from Britannia minor (`` Lesser Britain''), the continental region which
approximates to modern Brittany, which had been settled in the fifth and sixth centuries by migrants from Britain. The term Great Britain was first used
officially in 1474, in the instrument drawing up the proposal for a marriage between Cecily the daughter of Edward IV of England, and James the son of James III
of Scotland, which described it as ``this Nobill Isle, callit Gret Britanee ''. It was used again in 1604, when King James VI and I styled himself`` King of
Great Brittaine, France and Ireland''.
</item 31>

<item 32>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion. Under common law, the Crown
is inherited by a sovereign's children or by a childless sovereign's nearest collateral line. The Bill of Rights 1689 and the Act of Settlement 1701, restrict
succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that are in ``communion with the Church of England ''. Spouses of Roman
Catholics were disqualified from 1689 until the law was amended in 2015. Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 32>

<item 33>
William Banting
In the early 19th century, the family business of William Banting of St. James’s Street, London, was among the most eminent companies of funeral directors in
Britain. As funeral directors to the Royal Household itself, the Banting family conducted the funerals of King George III in 1820, King George IV in 1830, the
Duke of Gloucester in 1834, the Duke of Wellington in 1852, Prince Albert in 1861, Prince Leopold in 1884, Queen Victoria in 1901, and King Edward VII in 1910.
The royal undertaking warrant for the Banting family eventually ended in 1928 with the retirement of William Westport Banting.
</item 33>

<item 34>
Glorious Revolution
The Glorious Revolution, also called the Revolution of 1688, was the overthrow of King James II of England (James VII of Scotland) by a union of English
Parliamentarians with the Dutch stadtholder William III, Prince of Orange. William's successful invasion of England with a Dutch fleet and army led to his
ascension to the throne as William III of England jointly with his wife, Mary II, James's daughter, after the Declaration of Right, leading to the Bill of
Rights 1689.
</item 34>

<item 35>
Thomas Roe
In 1614, Roe was elected Member of Parliament for Tamworth. From 1615 to 1618, he was ambassador to the court at Agra, India, of the Great Mughal Ruler,
Jahangir. The principal object of the mission was to obtain protection for the East India Company `s factory at Surat. At the Mughal court, Roe allegedly became
a favorite of Jahangir and may have been his drinking partner. This greatly enhanced Roe's status with the Mughals. His journal was a valuable source of
information for the reign of Jahangir.
</item 35>

<item 36>
American Revolutionary War
Date April 19, 1775 -- September 3, 1783 (8 years, 4 months and 15 days) Ratification effective: May 12, 1784 (9 years and 23 days) Location Eastern North
America, Caribbean Sea, Indian subcontinent, Africa, the Atlantic Ocean, and the Indian Ocean Result Allied victory: Peace of Paris British recognition of
American independence End of the First British Empire British retention of Canada and Gibraltar Territorial changes Great Britain cedes to the United States the
area east of the Mississippi River and south of the Great Lakes and St. Lawrence River Great Britain cedes East Florida, West Florida, and Menorca to Spain
Great Britain cedes Tobago and Senegal to France Dutch Republic cedes Negapatnam to Great Britain
</item 36>

<item 37>
Rajasinha II of Kandy
Rajasimha II, also known as Rajasingha II (pre coronation, Prince Mahastana), was a Sinhalese King, reigned 1629 – 6 December 1687; third king of the kingdom of
Kandy in Sri Lanka. Rajasingha requested Dutch aid to help expel the Portuguese from the island, which they successfully did in 1656. By this time however it
had become clear to the Kandyans that the Dutch not only intended to expel the Portuguese but to replace them as the major colonial power on the island, and
from 1645 onwards Rajasingha was engaged in sporadic warfare with his erstwhile allies.
</item 37>

<item 38>
Mary II of England
13 February 1689 – 28 December 1694: Her Majesty The QueenThe joint style of William III and Mary II was "William and Mary, by the Grace of God, King and Queen
of England, France and Ireland, Defenders of the Faith, etc." when they ascended the English throne. From 11 April 1689—when the Estates of Scotland recognised
them as sovereigns—the royal couple used the style "William and Mary, by the Grace of God, King and Queen of England, Scotland, France and Ireland, Defenders of
the Faith, etc.".
</item 38>

<item 39>
Buckingham Palace
Buckingham Palace (UK: / ˈbʌkɪŋəm ˈpælɪs /) is the London residence and administrative headquarters of the reigning monarch of the United Kingdom. Located in
the City of Westminster, the palace is often at the centre of state occasions and royal hospitality. It has been a focal point for the British people at times
of national rejoicing and mourning.
</item 39>

<item 40>
Marni Nixon
In 1962, she also sang Wood's high notes in Gypsy. For My Fair Lady in 1964, she again worked with the female lead of the film, Audrey Hepburn, to perform the
songs of Hepburn's character Eliza. Because of her uncredited dubbing work in these films, Time magazine called her`` The Ghostess with the Mostest''.
</item 40>

<item 41>
Finances of the British royal family
The British royal family is financed by the hereditary revenues of the Crown. The British Parliament uses a percentage of the Crown Estate, a part of the
Crown's hereditary revenues belonging to the sovereign that is placed at the disposal of the House of Commons, to meet the costs of the sovereign's official
expenditures. This includes the costs of the upkeep of the various royal residences, staffing, travel and state visits, public engagements, and official
entertainment. Other sources of income include revenues from the Duchies of Lancaster and Cornwall, a parliamentary annuity, and income from private
investments. The Keeper of the Privy Purse is Head of the Privy Purse and Treasurer's Office and has overall responsibility for the management of the
sovereign's financial affairs.
</item 41>

<item 42>
List of British monarchy records
The shortest - reigning monarch was Lady Jane Grey who ruled for 9 days from 6 July until 15 July 1553 (although she was only proclaimed queen by the Lords of
the Council on 10 July). Note: Jane's reign is disputed.
</item 42>

<item 43>
Bermuda
Because of its limited land area, Bermuda has had difficulty with over-population. In the first two centuries of settlement, it relied on steady human
emigration to keep the population manageable.[citation needed] Before the American Revolution more than ten thousand Bermudians (over half of the total
population through the years) gradually emigrated, primarily to the Southern United States. As Great Britain displaced Spain as the dominant European imperial
power, it opened up more land for colonial development. A steady trickle of outward migration continued. With seafaring the only real industry in the early
decades, by the end of the 18th century, at least a third of the island's manpower was at sea at any one time.
</item 43>

<item 44>
African Meeting House
The façade of the African Meeting House is an adaptation of a design for a townhouse published by Boston architect Asher Benjamin. In addition to its religious
and educational activities, the meeting house became a place for celebrations and political and anti-slavery meetings. The African Meeting House was remodeled
by the congregation in the 1850s.
</item 44>

<item 45>
Edmund Burke
The most famous passage in Burke's Reflections was his description of the events of 5–6 October 1789 and the part of Marie-Antoinette in them. Burke's account
differs little from modern historians who have used primary sources. His use of flowery language to describe it, however, provoked both praise and criticism.
Philip Francis wrote to Burke saying that what he wrote of Marie-Antoinette was "pure foppery". Edward Gibbon, however, reacted differently: "I adore his
chivalry". Burke was informed by an Englishman who had talked with the Duchesse de Biron, that when Marie-Antoinette was reading the passage, she burst into
tears and took considerable time to finish reading it. Price had rejoiced that the French king had been "led in triumph" during the October Days, but to Burke
this symbolised the opposing revolutionary sentiment of the Jacobins and the natural sentiments of those who shared his own view with horror—that the ungallant
assault on Marie-Antoinette—was a cowardly attack on a defenceless woman.
</item 45>

<item 46>
Queen Victoria
Victoria married her first cousin, Prince Albert of Saxe-Coburg and Gotha, in 1840. Their nine children married into royal and noble families across the
continent, tying them together and earning her the sobriquet "the grandmother of Europe". After Albert's death in 1861, Victoria plunged into deep mourning and
avoided public appearances. As a result of her seclusion, republicanism temporarily gained strength, but in the latter half of her reign her popularity
recovered. Her Golden and Diamond Jubilees were times of public celebration.
</item 46>

<item 47>
Buckingham Palace
At the centre of this wing is the famous balcony with the Centre Room behind its glass doors. This is a Chinese-style saloon enhanced by Queen Mary, who,
working with the designer Sir Charles Allom, created a more "binding" Chinese theme in the late 1920s, although the lacquer doors were brought from Brighton in
1873. Running the length of the piano nobile of the east wing is the great gallery, modestly known as the Principal Corridor, which runs the length of the
eastern side of the quadrangle. It has mirrored doors, and mirrored cross walls reflecting porcelain pagodas and other oriental furniture from Brighton. The
Chinese Luncheon Room and Yellow Drawing Room are situated at each end of this gallery, with the Centre Room obviously placed in the centre.
</item 47>

<item 48>
John, King of England
The new peace would only last for two years; war recommenced in the aftermath of John's decision in August 1200 to marry Isabella of Angoulême. In order to
remarry, John first needed to abandon Isabel, Countess of Gloucester, his first wife; John accomplished this by arguing that he had failed to get the necessary
papal permission to marry Isabel in the first place – as a cousin, John could not have legally wed her without this. It remains unclear why John chose to marry
Isabella of Angoulême. Contemporary chroniclers argued that John had fallen deeply in love with Isabella, and John may have been motivated by desire for an
apparently beautiful, if rather young, girl. On the other hand, the Angoumois lands that came with Isabella were strategically vital to John: by marrying
Isabella, John was acquiring a key land route between Poitou and Gascony, which significantly strengthened his grip on Aquitaine.[nb 5]
</item 48>

<item 49>
Marie Anne de Bourbon
Marie Anne de Bourbon, "Légitimée de France" (2 October 1666 – 3 May 1739) was the eldest legitimised daughter ("fille légitimée de France") of King Louis XIV
of France and his mistress Louise de La Vallière. At the age of thirteen, she was married to Louis Armand de Bourbon, Prince of Conti and as such was the
Princess of Conti by marriage. Her father's favourite daughter, Marie Anne was widowed in 1685 aged 19. She never married again and had no children. Following
her mother's retirement to a convent, Marie Anne continued to reside at her father's court and was later her mother's heiress. She later became the Duchess of
La Vallière in her own right.
</item 49>

<item 50>
Hobcaw Barony
Hobcaw Barony is a tract on a peninsula called Waccamaw Neck between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina. Much of Hobcaw
Barony is south of US Highway 17. The land was purchased by the investor, philanthropist, presidential advisor, and South Carolina native Bernard M. Baruch
between 1905 and 1907 for a winter hunting retreat. Later, his eldest child, Belle W. Baruch, began purchasing the property from her father beginning in 1936.
By 1956, Belle owned Hobcaw Barony entirely. Upon her death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research
preserve. The property includes more than 37 historic buildings and structures representative of the eras of both 18th & 19th century rice cultivation and 20th
century winter retreats. Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
</item 50>

<item 51>
Charles Edmund Nugent
Nugent served in the naval brigade in the invasions of Martinique, Saint Lucia, and Guadaloupe during the French Revolutionary Wars and, when William Cornwallis
assumed command of the blockade of Brest, Nugent was selected to serve as his Captain of the Fleet during the Napoleonic Wars. He never commanded any fleet or
naval station but did rise to the highest rank in the Navy.
</item 51>

<item 52>
Saint Helena
Executive authority in Saint Helena is vested in Queen Elizabeth II and is exercised on her behalf by the Governor of Saint Helena. The Governor is appointed by
the Queen on the advice of the British government. Defence and Foreign Affairs remain the responsibility of the United Kingdom.
</item 52>

<item 53>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 53>

<item 54>
Kennedy Compound
Ted Kennedy also bought President Kennedy's house from his daughter, Caroline Kennedy. This house now belongs to Ted Kennedy Jr.
</item 54>

<item 55>
Liberia
Liberia has a long, rich history in textile arts and quilting, as the settlers brought with them their sewing and quilting skills. Liberia hosted National Fairs
in 1857 and 1858 in which prizes were awarded for various needle arts. One of the most well-known Liberian quilters was Martha Ann Ricks, who presented a quilt
featuring the famed Liberian coffee tree to Queen Victoria in 1892. When President Ellen Johnson Sirleaf moved into the Executive Mansion, she reportedly had a
Liberian-made quilt installed in her presidential office.
</item 55>

<item 56>
New Netherland
who had been dispatched to secure the valley. Many Dutch settlers were sold into slavery in Virginia on Carr's orders, and an entire Mennonite settlement was
wiped out, led by Pieter Corneliszoon Plockhoy near modern Lewes, Delaware. The 1667 Treaty of Breda ended the Second Anglo - Dutch War; the Dutch did not press
their claims on New Netherland, and the status quo was maintained, with the Dutch occupying Suriname and the nutmeg island of Run.
</item 56>

<item 57>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 57>

<item 58>
Elizabeth II
Despite the death of Queen Mary on 24 March, the coronation on 2 June 1953 went ahead as planned, as Mary had asked before she died. The ceremony in Westminster
Abbey, with the exception of the anointing and communion, was televised for the first time.[d] Elizabeth's coronation gown was embroidered on her instructions
with the floral emblems of Commonwealth countries: English Tudor rose; Scots thistle; Welsh leek; Irish shamrock; Australian wattle; Canadian maple leaf; New
Zealand silver fern; South African protea; lotus flowers for India and Ceylon; and Pakistan's wheat, cotton, and jute.
</item 58>

<item 59>
Queen Victoria
Victoria's self-imposed isolation from the public diminished the popularity of the monarchy, and encouraged the growth of the republican movement. She did
undertake her official government duties, yet chose to remain secluded in her royal residences—Windsor Castle, Osborne House, and the private estate in Scotland
that she and Albert had acquired in 1847, Balmoral Castle. In March 1864, a protester stuck a notice on the railings of Buckingham Palace that announced "these
commanding premises to be let or sold in consequence of the late occupant's declining business". Her uncle Leopold wrote to her advising her to appear in
public. She agreed to visit the gardens of the Royal Horticultural Society at Kensington and take a drive through London in an open carriage.
</item 59>

<item 60>
Wedding dress of Princess Elizabeth
The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh on 20 November 1947 in
Westminster Abbey. Given the rationing of clothing at the time, she still had to purchase the material using ration coupons. The dress was designed by Norman
Hartnell. Hartnell's signature was said to be embroidery, and he enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain,
lustrous silks". The dress was made of soft Damascus Prokar, with a high neckline, tailored bodice and a short train.
</item 60>

<item 61>
Gift of Screws
Gift of Screws is the fifth solo album by American musician and Fleetwood Mac vocalist/guitarist Lindsey Buckingham, and was released on September 15, 2008.
"Gift of Screws" peaked at #48 on the Billboard 200 album chart in September 2008. Additionally, it also reached number #15 on the Billboard Rock Album Chart.
</item 61>

<item 62>
Liberia
Numerous immigrants have come as merchants and become a major part of the business community, including Lebanese, Indians, and other West African nationals.
There is a high percentage of interracial marriage between ethnic Liberians and the Lebanese, resulting in a significant mixed-race population especially in and
around Monrovia. A small minority of Liberians of European descent reside in the country.[better source needed] The Liberian constitution restricts citizenship
to people of Black African descent.
</item 62>

<item 63>
Shirley Plantation
Shirley Plantation is an estate located on the north bank of the James River in Charles City County, Virginia, USA. It is located on State Route 5, a scenic
byway which runs between the independent cities of Richmond and Williamsburg. Shirley Plantation is the oldest active plantation in Virginia and is the oldest
family-owned business in North America, dating back to 1614 with operations starting in 1638. The plantation was added to the National Register in 1969 and
declared a National Historic Landmark in 1970.
</item 63>

<item 64>
List of governors of the Gold Coast
Sir William St. John, 1621 -- 1623 William Greenhill, 1660 Henry Nurse, 1685 John Bloome, 1691 Baggs, 1697 -- 1701 Thomas Dalby, 1701 -- 1708 Henry Meredith,
died 1812 after being killed by locals. Author of 'An Account of the Gold Coast of Africa: With a Brief History of the African Company.'
</item 64>

<item 65>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 65>

<item 66>
Finances of the British royal family
The British royal family is financed mainly by the hereditary revenues of the Crown. The British Parliament uses a percentage of the Crown Estate, a part of the
Crown's hereditary revenues belonging to the sovereign that is placed at the disposal of the House of Commons, to meet the costs of the sovereign's official
expenditures. This includes the costs of the upkeep of the various royal residences, staffing, travel and state visits, public engagements, and official
entertainment. Other sources of income include revenues from the Duchies of Lancaster and Cornwall, a parliamentary annuity, and income from private
investments. The Keeper of the Privy Purse is Head of the Privy Purse and Treasurer's Office and has overall responsibility for the management of the
sovereign's financial affairs.
</item 66>

<item 67>
Edward VIII
Edward was born on 23 June 1894 at White Lodge, Richmond Park, on the outskirts of London during the reign of his great-grandmother Queen Victoria. He was the
eldest son of the Duke and Duchess of York (later King George V and Queen Mary). His father was the son of the Prince and Princess of Wales (later King Edward
VII and Queen Alexandra). His mother was the eldest daughter of the Duke and Duchess of Teck (Francis and Mary Adelaide). At the time of his birth, he was third
in the line of succession to the throne, behind his grandfather and father.
</item 67>

<item 68>
Buckingham Chantry Chapel
Buckingham Chantry Chapel (also known as the Old Latin School) is a 15th-century chapel and a National Trust property in Buckingham, Buckinghamshire, England.
The chapel is the oldest building in Buckingham and is noted in particular for its Norman doorway. Few buildings in Buckingham date to before the 18th century,
as a large fire destroyed much of the town in 1725. The chapel is a Grade II* listed building, being added to the list by English Heritage on 13 October 1952.
</item 68>

<item 69>
Westminster Abbey
King Edward's Chair (or St Edward's Chair), the throne on which English and British sovereigns have been seated at the moment of coronation, is housed within
the abbey and has been used at every coronation since 1308. From 1301 to 1996 (except for a short time in 1950 when it was temporarily stolen by Scottish
nationalists), the chair also housed the Stone of Scone upon which the kings of Scots are crowned. Although the Stone is now kept in Scotland, in Edinburgh
Castle, at future coronations it is intended that the Stone will be returned to St Edward's Chair for use during the coronation ceremony.[citation needed]
</item 69>

<item 70>
Joan Shorenstein
In 1985 Joan Shorenstein died of breast cancer and the following year, her parents donated $5 million to Harvard University to establish what is now known as
the Shorenstein Center on Media, Politics and Public Policy. It is currently run by the former Senior Vice President and Deputy Publisher of the "Los Angeles
Times," Nicco Mele.
</item 70>

<item 71>
Westminster Abbey
Since the coronations in 1066 of both King Harold and William the Conqueror, coronations of English and British monarchs were held in the abbey. In 1216, Henry
III was unable to be crowned in London when he first came to the throne, because the French prince Louis had taken control of the city, and so the king was
crowned in Gloucester Cathedral. This coronation was deemed by the Pope to be improper, and a further coronation was held in the abbey on 17 May 1220. The
Archbishop of Canterbury is the traditional cleric in the coronation ceremony.[citation needed]
</item 71>

<item 72>
Elizabeth II
When her father died in February 1952, she became Head of the Commonwealth and queen regnant of seven independent Commonwealth countries: the United Kingdom,
Canada, Australia, New Zealand, South Africa, Pakistan, and Ceylon. She has reigned through major constitutional changes, such as devolution in the United
Kingdom, Canadian patriation, and the decolonisation of Africa. Between 1956 and 1992, the number of her realms varied as territories gained independence and
realms, including South Africa, Pakistan, and Ceylon (renamed Sri Lanka), became republics. Her many historic visits and meetings include a state visit to the
Republic of Ireland and visits to or from five popes. Significant events have included her coronation in 1953 and the celebrations of her Silver, Golden, and
Diamond Jubilees in 1977, 2002, and 2012 respectively. In 2017, she became the first British monarch to reach a Sapphire Jubilee. She is the longest - lived and
longest - reigning British monarch as well as the world's longest - reigning queen regnant and female head of state, the oldest and longest - reigning current
monarch and the longest - serving current head of state.
</item 72>

<item 73>
British Togoland
Following the Second World War, the political status of British Togoland changed – it became a United Nations Trust Territory, although still administered by
the United Kingdom. During the decolonization of Africa, a plebiscite was organised in British Togoland in May 1956 to decide the future of the territory. A
majority of voters taking part voted to merge the territory with the neighbouring Gold Coast, a British Crown colony.
</item 73>

<item 74>
North African elephant
The North African elephant ("Loxodonta africana pharaohensis") was a subspecies of the African bush elephant ("Loxodonta africana"), or possibly a separate
elephant species, that existed in North Africa, north of the Sahara, until becoming extinct in Roman times. These were the famous war elephants used by Carthage
in the Punic Wars, their conflict with the Roman Republic. Although the subspecies has been formally described, it has not been widely recognized by
taxonomists. Other names for this animal include the "North African forest elephant", "Carthaginian elephant", and "Atlas elephant". Originally, its natural
range probably extended across North Africa and down to the present Sudanese and Eritrean coasts.
</item 74>

<item 75>
Saint Helena
In 1657, Oliver Cromwell granted the English East India Company a charter to govern Saint Helena and the following year the company decided to fortify the
island and colonise it with planters. The first governor, Captain John Dutton, arrived in 1659, making Saint Helena one of Britain's oldest colonies outside
North America and the Caribbean. A fort and houses were built. After the Restoration of the English monarchy in 1660, the East India Company received a royal
charter giving it the sole right to fortify and colonise the island. The fort was renamed James Fort and the town Jamestown, in honour of the Duke of York,
later James II of England.
</item 75>

<item 76>
White Queen (Through the Looking-Glass)
White Queen Alice character Alice and the White Queen. Art by John Tenniel (1865) First appearance Through the Looking - Glass Created by Lewis Carroll
Portrayed by Anne Hathaway (Alice in Wonderland, Alice Through the Looking Glass) Emma Rigby (Once Upon a Time in Wonderland) Information Species Human Gender
Female Occupation Queen Spouse (s) White King Children Lily (a pawn) Nationality Looking - Glass Land
</item 76>

<item 77>
Napoleon
Napoleon's coronation took place on December 2, 1804. Two separate crowns were brought for the ceremony: a golden laurel wreath recalling the Roman Empire and a
replica of Charlemagne's crown. Napoleon entered the ceremony wearing the laurel wreath and kept it on his head throughout the proceedings. For the official
coronation, he raised the Charlemagne crown over his own head in a symbolic gesture, but never placed it on top because he was already wearing the golden
wreath. Instead he placed the crown on Josephine's head, the event commemorated in the officially sanctioned painting by Jacques-Louis David. Napoleon was also
crowned King of Italy, with the Iron Crown of Lombardy, at the Cathedral of Milan on May 26, 1805. He created eighteen Marshals of the Empire from amongst his
top generals to secure the allegiance of the army.
</item 77>

<item 78>
Elizabeth II
Elizabeth's only sibling, Princess Margaret, was born in 1930. The two princesses were educated at home under the supervision of their mother and their
governess, Marion Crawford. Lessons concentrated on history, language, literature and music. Crawford published a biography of Elizabeth and Margaret's
childhood years entitled The Little Princesses in 1950, much to the dismay of the royal family. The book describes Elizabeth's love of horses and dogs, her
orderliness, and her attitude of responsibility. Others echoed such observations: Winston Churchill described Elizabeth when she was two as "a character. She
has an air of authority and reflectiveness astonishing in an infant." Her cousin Margaret Rhodes described her as "a jolly little girl, but fundamentally
sensible and well-behaved".
</item 78>

<item 79>
List of monarchs in Britain by length of reign
Queen Elizabeth II became the longest - reigning British monarch on 9 September 2015 when she surpassed the reign of her great - great - grandmother Victoria.
On 6 February 2017 she became the first British monarch to celebrate a sapphire jubilee, commemorating 65 years on the throne.
</item 79>

<item 80>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 80>

<item 81>
Margaret Tudor
Margaret Tudor (28 November 1489 – 18 October 1541) was Queen of Scots from 1503 until 1513 by marriage to James IV of Scotland and then, after her husband died
fighting the English, she became regent for their son James V of Scotland from 1513 until 1515. She was born at Westminster Palace as the eldest daughter of
King Henry VII of England and Elizabeth of York, and granddaughter of Margaret Beaufort, Edward IV of England and Queen Elizabeth Woodville. Margaret Tudor had
several pregnancies, but most of her children died young or were stillborn. As queen dowager she married Archibald Douglas, 6th Earl of Angus. Through her first
and second marriages, respectively, Margaret was the grandmother of both Mary, Queen of Scots, and Mary's second husband, Lord Darnley. Margaret's marriage in
1503 to James IV linked the royal houses of England and Scotland, which a century later resulted in the Union of the Crowns. Upon his ascent to the English
throne, Margaret's great-grandson, James VI and I, was the first person to be monarch of both Scotland and England.
</item 81>

<item 82>
Second Liberian Civil War
Second Liberian Civil War Part of the Liberian Civil Wars Liberian government soldiers fighting in the Old Bridge in Monrovia. Date 21 April 1999 -- 18 August
2003 (4 years, 3 months and 4 weeks) Location Liberia Result LURD / MODEL victory Charles Taylor exiled to Nigeria Transitional Government of Liberia installed
Accra Peace Agreement signed United Nations Mission in Liberia deployed Belligerents Liberian government Armed Forces of Liberia ATU SOD SSS NPFL militias RUF
Rebel groups: LURD MODEL Supported by: Sierra Leone Guinea United Kingdom United States Commanders and leaders Charles Taylor Benjamin Yeaten Chucky Taylor Sam
Bockarie Sekou Conneh Thomas Nimely Casualties and losses 150,000 -- 300,000 people killed
</item 82>

<item 83>
Guam
Believed to be a stowaway on a U.S. military transport near the end of World War II, the brown tree snake (Boiga irregularis) was accidentally introduced to
Guam, that previously had no native species of snake. It nearly eliminated the native bird population. The problem was exacerbated because the reptile has no
natural predators on the island. The brown tree snake, known locally as the kulebla, is native to northern and eastern coasts of Australia, Papua New Guinea,
and the Solomon Islands. While slightly venomous, the snake is relatively harmless to human beings. Although some studies have suggested a high density of these
serpents on Guam, residents rarely see the nocturnal creatures. The United States Department of Agriculture has trained detector dogs to keep the snakes out of
the island's cargo flow. The United States Geological Survey also has dogs capable of detecting snakes in forested environments around the region's islands.
</item 83>

<item 84>
Elizabeth II
Elizabeth gave birth to her first child, Prince Charles, on 14 November 1948. One month earlier, the King had issued letters patent allowing her children to use
the style and title of a royal prince or princess, to which they otherwise would not have been entitled as their father was no longer a royal prince. A second
child, Princess Anne, was born in 1950.
</item 84>

<item 85>
Elizabeth II
Elizabeth's many historic visits and meetings include a state visit to the Republic of Ireland and reciprocal visits to and from the Pope. She has seen major
constitutional changes, such as devolution in the United Kingdom, Canadian patriation, and the decolonisation of Africa. She has also reigned through various
wars and conflicts involving many of her realms. She is the world's oldest reigning monarch as well as Britain's longest-lived. In 2015, she surpassed the reign
of her great-great-grandmother, Queen Victoria, to become the longest-reigning British head of state and the longest-reigning queen regnant in world history.
</item 85>

<item 86>
Treebeard
In Peter Jackson's films The Lord of the Rings: The Two Towers (2002) and The Lord of the Rings: The Return of the King (2003), Treebeard is a combination of a
large animatronic model and a CGI construct; his voice is performed by John Rhys - Davies, who also portrays Gimli. In The Two Towers, Merry and Pippin run into
the Fangorn Forest in an attempt to escape a band of Uruk - hai and orcs that kidnapped them. There, they are pursued by one orc. Treebeard awakens, crushes the
orc, and takes Merry and Pippin to the ``White Wizard ''(later revealed to be a revived Gandalf) to see if they were`` little orcs'' or not. Assured that they
are not orcs, Treebeard keeps the hobbits with him for safety. The Ents at the Entmoot decline Merry and Pippin's request for help.
</item 86>

<item 87>
Buckingham Palace
Various owners leased it from royal landlords and the freehold was the subject of frenzied speculation during the 17th century. By then, the old village of Eye
Cross had long since fallen into decay, and the area was mostly wasteland. Needing money, James I sold off part of the Crown freehold but retained part of the
site on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk. (This is at the northwest corner of today's palace.) Clement
Walker in Anarchia Anglicana (1649) refers to "new-erected sodoms and spintries at the Mulberry Garden at S. James's"; this suggests it may have been a place of
debauchery. Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.
</item 87>

<item 88>
Olivia Mariamne Devenish
Olivia Mariamne Devenish (16 February 1771 – 26 November 1814), was the spouse of Thomas Stamford Raffles, vice governor of Java (1811–1816), from 1805 to 1814.
A memorial monument was erected to her memory in the botanical garden of Buitenzorg (Bogor).
</item 88>

<item 89>
Napoleon
The settlements at Tilsit gave Napoleon time to organize his empire. One of his major objectives became enforcing the Continental System against the British. He
decided to focus his attention on the Kingdom of Portugal, which consistently violated his trade prohibitions. After defeat in the War of the Oranges in 1801,
Portugal adopted a double-sided policy. At first, John VI agreed to close his ports to British trade. The situation changed dramatically after the
Franco-Spanish defeat at Trafalgar; John grew bolder and officially resumed diplomatic and trade relations with Britain.
</item 89>

<item 90>
George VI
In May and June 1939, the King and Queen toured Canada and the United States. From Ottawa, the royal couple were accompanied throughout by Canadian Prime
Minister William Lyon Mackenzie King, to present themselves in North America as King and Queen of Canada. George was the first reigning monarch of Canada to
visit North America, although he had been to Canada previously as Prince Albert and as Duke of York. Both Governor General of Canada Lord Tweedsmuir and
Mackenzie King hoped that the King's presence in Canada would demonstrate the principles of the Statute of Westminster 1931, which gave full sovereignty to the
British Dominions. On 19 May, George VI personally accepted and approved the Letter of Credence of the new U.S. Ambassador to Canada, Daniel Calhoun Roper; gave
Royal Assent to nine parliamentary bills; and ratified two international treaties with the Great Seal of Canada. The official royal tour historian, Gustave
Lanctot, wrote "the Statute of Westminster had assumed full reality" and George gave a speech emphasising "the free and equal association of the nations of the
Commonwealth".
</item 90>

<item 91>
Buckingham
Buckingham and the surrounding area has been settled for some time with evidence of Roman settlement found in several sites close the River Great Ouse,
including a temple south of the A421 at Bourton Grounds which was excavated in the 1960s and dated to the 3rd century AD. A possible Roman building was
identified at Castle Fields in the 19th century. Pottery, kiln furniture and areas of burning found at Buckingham industrial estate suggest the site of some
early Roman pottery kilns here.
</item 91>

<item 92>
Christmas tree
Although the tradition of decorating the home with evergreens was long established, the custom of decorating an entire small tree was unknown in Britain until
some two centuries ago. At the time of the personal union with Hanover, George III's German - born wife, Charlotte of Mecklenburg - Strelitz, introduced a
Christmas tree at a party she gave for children in 1800. The custom did not at first spread much beyond the royal family. Queen Victoria as a child was familiar
with it and a tree was placed in her room every Christmas. In her journal for Christmas Eve 1832, the delighted 13 - year - old princess wrote:
</item 92>

<item 93>
Raid on Richmond
Prior to the beginning of the raid, Thomas Jefferson, the then - Governor of Virginia, had moved the capital of Virginia from Williamsburg to Richmond, because
of its strategically central, defensible location. In the event of an attack, Jefferson moved all of the town's military supplies to a foundry five miles
outside of Richmond. Little did Jefferson know how big of an attack would soon follow.
</item 93>

<item 94>
Harriet Arbuthnot
Born into the periphery of the British aristocracy and married to a politician and member of the establishment, she was perfectly placed to meet all the key
figures of the Regency and late Napoleonic eras. Recording meetings and conversations often verbatim, she has today become the "Mrs. Arbuthnot" quoted in many
biographies and histories of the era. Her observations and memories of life within the British establishment are not confined to individuals but document
politics, great events and daily life with an equal attention to detail, providing historians with a clear picture of the events described. Her diaries were
themselves finally published in 1950 as The Journal of Mrs Arbuthnot.
</item 94>

<item 95>
Borough House Plantation
Borough House Plantation, also known as Borough House, Hillcrest Plantation and Anderson Place, is an historic plantation on South Carolina Highway 261, north
of its intersection with U.S. Route 76/US Route 378 in Stateburg, in the High Hills of Santee near Sumter, South Carolina. A National Historic Landmark, the
plantation is noted as the largest assemblage of high-style pisé (rammed earth) structures in the United States. The main house and six buildings on the
plantation were built using this technique, beginning in 1821. The plantation is also notable as the home of Confederate Army General Richard H. Anderson.
</item 95>

<item 96>
Buckingham Palace
Buckingham Palace (UK: ) is the London residence and administrative headquarters of the monarch of the United Kingdom. Located in the City of Westminster, the
palace is often at the centre of state occasions and royal hospitality. It has been a focal point for the British people at times of national rejoicing and
mourning.
</item 96>

<item 97>
Queen Victoria
According to one of her biographers, Giles St Aubyn, Victoria wrote an average of 2,500 words a day during her adult life. From July 1832 until just before her
death, she kept a detailed journal, which eventually encompassed 122 volumes. After Victoria's death, her youngest daughter, Princess Beatrice, was appointed
her literary executor. Beatrice transcribed and edited the diaries covering Victoria's accession onwards, and burned the originals in the process. Despite this
destruction, much of the diaries still exist. In addition to Beatrice's edited copy, Lord Esher transcribed the volumes from 1832 to 1861 before Beatrice
destroyed them. Part of Victoria's extensive correspondence has been published in volumes edited by A. C. Benson, Hector Bolitho, George Earle Buckle, Lord
Esher, Roger Fulford, and Richard Hough among others.
</item 97>

<item 98>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 98>

<item 99>
Dwight D. Eisenhower
That evening, Eisenhower's body was placed onto a train en route to Abilene, Kansas, the last time a funeral train has been used as part of funeral proceedings
of an American president. His body arrived on April 2, and was interred later that day in a small chapel on the grounds of the Eisenhower Presidential Library.
The president's body was buried as a General of the Army. The family used an $80 standard soldier's casket, and dressed Eisenhower's body in his famous short
green jacket. His only medals worn were: the Army Distinguished Service Medal with three oak leaf clusters, the Navy Distinguished Service Medal, and the Legion
of Merit. Eisenhower is buried alongside his son Doud, who died at age 3 in 1921. His wife Mamie was buried next to him after her death in 1979.
</item 99>

<item 100>
1971 New Year Honours
The New Year Honours 1971 were appointments in many of the Commonwealth realms of Queen Elizabeth II to various orders and honours to reward and highlight good
works by citizens of those countries. They were announced in supplements to the "London Gazette" of 31 December 1970 to celebrate the year passed and mark the
beginning of 1971.
</item 100>
=== END ITEM id=e4ca00522f4572dd ===
