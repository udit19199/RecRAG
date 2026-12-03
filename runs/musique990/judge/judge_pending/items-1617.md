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

=== ITEM id=cc9485737c346387 ===
Gold sentences and facts:
Sentence 0: Queen Elizabeth II became the longest - reigning British monarch on 9 September 2015 when she surpassed the reign of her great - great - grandmother Victoria. On 6 February 2017 she became the first British monarch to celebrate a sapphire jubilee, commemorating 65 years on the throne.
  Fact 0.0: Queen Elizabeth II became the longest-reigning British monarch on 9 September 2015.
  Fact 0.1: Queen Elizabeth II surpassed the reign of her great-great-grandmother Victoria on 9 September 2015.
  Fact 0.2: Victoria was Queen Elizabeth II's great-great-grandmother.
  Fact 0.3: On 6 February 2017, Queen Elizabeth II became the first British monarch to celebrate a sapphire jubilee.
  Fact 0.4: The sapphire jubilee commemorates 65 years on the throne.
Sentence 1: The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh on 20 November 1947 in Westminster Abbey. Given the rationing of clothing at the time, she still had to purchase the material using ration coupons. The dress was designed by Norman Hartnell. Hartnell's signature was said to be embroidery, and he enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain, lustrous silks". The dress was made of soft Damascus Prokar, with a high neckline, tailored bodice and a short train.
  Fact 1.0: The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh.
  Fact 1.1: The wedding took place on 20 November 1947 in Westminster Abbey.
  Fact 1.2: Given the rationing of clothing at the time, Princess Elizabeth still had to purchase the material using ration coupons.
  Fact 1.3: The wedding dress was designed by Norman Hartnell.
  Fact 1.4: Hartnell's signature was said to be embroidery.
  Fact 1.5: Hartnell enjoyed working with soft, floating fabrics, particularly tulle and chiffon, and with plain, lustrous silks.
  Fact 1.6: The wedding dress was made of soft Damascus Prokar.
  Fact 1.7: The wedding dress had a high neckline, a tailored bodice and a short train.

Retrieved items:
<item 1>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him/her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top-ranked amateur players; professional players were prohibited from participating. This changed with the advent of the open era in
1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia Wade
in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 1>

<item 2>
Union Jack
The origins of the earlier flag of Great Britain date back to 1606. James VI of Scotland had inherited the English and Irish thrones in 1603 as James I, thereby
uniting the crowns of England, Scotland, and Ireland in a personal union, although the three kingdoms remained separate states. On 12 April 1606, a new flag to
represent this regal union between England and Scotland was specified in a royal decree, according to which the flag of England (a red cross on a white
background, known as St George's Cross), and the flag of Scotland (a white saltire on a blue background, known as the Saltire or St Andrew's Cross), would be
joined together, forming the flag of England and Scotland for maritime purposes. King James also began to refer to a ``Kingdom of Great Britaine '', although
the union remained a personal one.
</item 2>

<item 3>
Queen Victoria
Her reign of 63 years and seven months was longer than that of any of her predecessors and is known as the Victorian era. It was a period of industrial,
cultural, political, scientific, and military change within the United Kingdom, and was marked by a great expansion of the British Empire. She was the last
British monarch of the House of Hanover. Her son and successor, Edward VII, initiated the House of Saxe-Coburg and Gotha, the line of his father.
</item 3>

<item 4>
Queen Victoria
Victoria (Alexandrina Victoria; 24 May 1819 -- 22 January 1901) was Queen of the United Kingdom of Great Britain and Ireland from 20 June 1837 until her death.
On 1 May 1876, she adopted the additional title of Empress of India.
</item 4>

<item 5>
Margaret Tudor
Margaret Tudor (28 November 1489 – 18 October 1541) was Queen of Scots from 1503 until 1513 by marriage to James IV of Scotland and then, after her husband died
fighting the English, she became regent for their son James V of Scotland from 1513 until 1515. She was born at Westminster Palace as the eldest daughter of
King Henry VII of England and Elizabeth of York, and granddaughter of Margaret Beaufort, Edward IV of England and Queen Elizabeth Woodville. Margaret Tudor had
several pregnancies, but most of her children died young or were stillborn. As queen dowager she married Archibald Douglas, 6th Earl of Angus. Through her first
and second marriages, respectively, Margaret was the grandmother of both Mary, Queen of Scots, and Mary's second husband, Lord Darnley. Margaret's marriage in
1503 to James IV linked the royal houses of England and Scotland, which a century later resulted in the Union of the Crowns. Upon his ascent to the English
throne, Margaret's great-grandson, James VI and I, was the first person to be monarch of both Scotland and England.
</item 5>

<item 6>
Consort Dowager Zhao
Very little is known about the future Consort Dowager Zhao's background. It is known that she was considered very beautiful and was favored by Liu Yan. In 920,
she gave birth to his third son Liu Hongdu — who would effectively become his oldest son since Liu Hongdu's older brothers Liu Yaoshu (劉耀樞) and Liu Guitu (劉龜圖)
would both die early. During Liu Yan's "Dayou" era (928-942), she would receive the imperial consort title "Zhaoyi" (昭儀).
</item 6>

<item 7>
Queen Victoria
In 1853, Victoria gave birth to her eighth child, Leopold, with the aid of the new anaesthetic, chloroform. Victoria was so impressed by the relief it gave from
the pain of childbirth that she used it again in 1857 at the birth of her ninth and final child, Beatrice, despite opposition from members of the clergy, who
considered it against biblical teaching, and members of the medical profession, who thought it dangerous. Victoria may have suffered from post-natal depression
after many of her pregnancies. Letters from Albert to Victoria intermittently complain of her loss of self-control. For example, about a month after Leopold's
birth Albert complained in a letter to Victoria about her "continuance of hysterics" over a "miserable trifle".
</item 7>

<item 8>
Buckingham Palace
Buckingham Palace (UK: / ˈbʌkɪŋəm ˈpælɪs /) is the London residence and administrative headquarters of the reigning monarch of the United Kingdom. Located in
the City of Westminster, the palace is often at the centre of state occasions and royal hospitality. It has been a focal point for the British people at times
of national rejoicing and mourning.
</item 8>

<item 9>
Christmas tree
Although the tradition of decorating the home with evergreens was long established, the custom of decorating an entire small tree was unknown in Britain until
some two centuries ago. At the time of the personal union with Hanover, George III's German - born wife, Charlotte of Mecklenburg - Strelitz, introduced a
Christmas tree at a party she gave for children in 1800. The custom did not at first spread much beyond the royal family. Queen Victoria as a child was familiar
with it and a tree was placed in her room every Christmas. In her journal for Christmas Eve 1832, the delighted 13 - year - old princess wrote:
</item 9>

<item 10>
Aircraft carrier
The British Royal Navy is constructing two new larger STOVL aircraft carriers, the Queen Elizabeth class, to replace the three Invincible-class carriers. The
ships will be named HMS Queen Elizabeth and HMS Prince of Wales. They will be able to operate up to 40 aircraft in peace time with a tailored group of up to 50,
and will have a displacement of 70,600 tonnes. The ships are due to become operational from 2020. Their primary aircraft complement will be made up of F-35B
Lightning IIs, and their ship's company will number around 680 with the total complement rising to about 1,600 when the air group is embarked. Defensive weapons
will include the Phalanx Close-In Weapons System for anti-aircraft and anti-missile defence; also 30 mm Automated Small Calibre Guns and miniguns for use
against fast attack craft. The two ships will be the largest warships ever built for the Royal Navy.
</item 10>

<item 11>
Cecily of York
Cecily of York, Viscountess Welles (20 March 1469 – 24 August 1507) was an English princess and the third, but eventual second surviving, daughter of Edward IV,
King of England and his queen consort Elizabeth Woodville, daughter of Richard Woodville, 1st Earl Rivers and Jacquetta of Luxembourg. She was First Lady of the
Bedchamber to the queen in 1485–1487.
</item 11>

<item 12>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Tim Pigott - Smith as Sir Henry Ponsonby Adeel Akhtar as Mohammed
Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury Julian Wadham as Alick Yorke Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as
Miss Phipps Jonathan Harden as The Kaiser Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur Bigge Sukh Ojla as Mrs. Karim
</item 12>

<item 13>
List of British monarchy records
The longest - lived British monarch and ruler is Queen Elizabeth II, the current monarch, who is aged 7004334780000000000 ♠ 91 years, 240 days.
</item 13>

<item 14>
Westminster Abbey
King Edward's Chair (or St Edward's Chair), the throne on which English and British sovereigns have been seated at the moment of coronation, is housed within
the abbey and has been used at every coronation since 1308. From 1301 to 1996 (except for a short time in 1950 when it was temporarily stolen by Scottish
nationalists), the chair also housed the Stone of Scone upon which the kings of Scots are crowned. Although the Stone is now kept in Scotland, in Edinburgh
Castle, at future coronations it is intended that the Stone will be returned to St Edward's Chair for use during the coronation ceremony.[citation needed]
</item 14>

<item 15>
Finances of the British royal family
The British royal family is financed mainly by the hereditary revenues of the Crown. The British Parliament uses a percentage of the Crown Estate, a part of the
Crown's hereditary revenues belonging to the sovereign that is placed at the disposal of the House of Commons, to meet the costs of the sovereign's official
expenditures. This includes the costs of the upkeep of the various royal residences, staffing, travel and state visits, public engagements, and official
entertainment. Other sources of income include revenues from the Duchies of Lancaster and Cornwall, a parliamentary annuity, and income from private
investments. The Keeper of the Privy Purse is Head of the Privy Purse and Treasurer's Office and has overall responsibility for the management of the
sovereign's financial affairs.
</item 15>

<item 16>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him / her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top - ranked amateur players, professional players were prohibited from participating. This changed with the advent of the open era
in 1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia
Wade in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 16>

<item 17>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 17>

<item 18>
Buckingham Palace
Buckingham Palace (UK: ) is the London residence and administrative headquarters of the monarch of the United Kingdom. Located in the City of Westminster, the
palace is often at the centre of state occasions and royal hospitality. It has been a focal point for the British people at times of national rejoicing and
mourning.
</item 18>

<item 19>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Adeel Akhtar as Mohammed Tim Pigott - Smith as Sir Henry Ponsonby
Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as Miss Phipps Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur
Bigge Julian Wadham as Alick Yorke Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury
</item 19>

<item 20>
Buckingham Palace
Widowed in 1861, the grief-stricken Queen withdrew from public life and left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House. For
many years the palace was seldom used, even neglected. In 1864, a note was found pinned to the fence of Buckingham Palace, saying: "These commanding premises to
be let or sold, in consequence of the late occupant's declining business." Eventually, public opinion forced the Queen to return to London, though even then she
preferred to live elsewhere whenever possible. Court functions were still held at Windsor Castle, presided over by the sombre Queen habitually dressed in
mourning black, while Buckingham Palace remained shuttered for most of the year.
</item 20>

<item 21>
Westminster Abbey
Since the coronation of William the Conqueror in 1066, all coronations of English and British monarchs have been in Westminster Abbey. There have been at least
16 royal weddings at the abbey since 1100. Two were of reigning monarchs (Henry I and Richard II), although, before 1919, there had been none for some 500
years.
</item 21>

<item 22>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 22>

<item 23>
Great Britain
After the Anglo - Saxon period, Britain was used as a historical term only. Geoffrey of Monmouth in his pseudohistorical Historia Regum Britanniae (c. 1136)
refers to the island as Britannia major (``Greater Britain ''), to distinguish it from Britannia minor (`` Lesser Britain''), the continental region which
approximates to modern Brittany, which had been settled in the fifth and sixth centuries by migrants from Britain. The term Great Britain was first used
officially in 1474, in the instrument drawing up the proposal for a marriage between Cecily the daughter of Edward IV of England, and James the son of James III
of Scotland, which described it as ``this Nobill Isle, callit Gret Britanee ''. It was used again in 1604, when King James VI and I styled himself`` King of
Great Brittaine, France and Ireland''.
</item 23>

<item 24>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first governor - general during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Monarch of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 24>

<item 25>
Governor of the Bank of England
The 120th and current Governor is the Canadian Mark Carney, appointed in 2013. He is the first non-Briton to be appointed to the post, but made a commitment to
the Prime Minister to take up British citizenship.
</item 25>

<item 26>
Harriet Arbuthnot
Born into the periphery of the British aristocracy and married to a politician and member of the establishment, she was perfectly placed to meet all the key
figures of the Regency and late Napoleonic eras. Recording meetings and conversations often verbatim, she has today become the "Mrs. Arbuthnot" quoted in many
biographies and histories of the era. Her observations and memories of life within the British establishment are not confined to individuals but document
politics, great events and daily life with an equal attention to detail, providing historians with a clear picture of the events described. Her diaries were
themselves finally published in 1950 as The Journal of Mrs Arbuthnot.
</item 26>

<item 27>
Queen Victoria
Victoria's self-imposed isolation from the public diminished the popularity of the monarchy, and encouraged the growth of the republican movement. She did
undertake her official government duties, yet chose to remain secluded in her royal residences—Windsor Castle, Osborne House, and the private estate in Scotland
that she and Albert had acquired in 1847, Balmoral Castle. In March 1864, a protester stuck a notice on the railings of Buckingham Palace that announced "these
commanding premises to be let or sold in consequence of the late occupant's declining business". Her uncle Leopold wrote to her advising her to appear in
public. She agreed to visit the gardens of the Royal Horticultural Society at Kensington and take a drive through London in an open carriage.
</item 27>

<item 28>
Queen Victoria
In 1839, Melbourne resigned after Radicals and Tories (both of whom Victoria detested) voted against a bill to suspend the constitution of Jamaica. The bill
removed political power from plantation owners who were resisting measures associated with the abolition of slavery. The Queen commissioned a Tory, Sir Robert
Peel, to form a new ministry. At the time, it was customary for the prime minister to appoint members of the Royal Household, who were usually his political
allies and their spouses. Many of the Queen's ladies of the bedchamber were wives of Whigs, and Peel expected to replace them with wives of Tories. In what
became known as the bedchamber crisis, Victoria, advised by Melbourne, objected to their removal. Peel refused to govern under the restrictions imposed by the
Queen, and consequently resigned his commission, allowing Melbourne to return to office.
</item 28>

<item 29>
Mary, Princess Royal and Countess of Harewood
Mary, Princess Royal and Countess of Harewood (Victoria Alexandra Alice Mary; 25 April 1897 – 28 March 1965) was a member of the British royal family. She was
the third child and only daughter of King George V and Queen Mary and was born during the reign of Queen Victoria, her great-grandmother. Mary was the paternal
aunt of the current British monarch, Queen Elizabeth II. Her education started at home. World War I brought Mary out of seclusion as she launched a charity
campaign to support British troops and sailors. She eventually became a nurse. Mary married Viscount Lascelles (later the Earl of Harewood) in 1922. She was an
avid collector of jewellery.
</item 29>

<item 30>
British passport
Safe conduct documents, usually notes signed by the monarch, were issued to foreigners as well as English subjects in medieval times. They were first mentioned
in an Act of Parliament, the Safe Conducts Act in 1414. Between 1540 and 1685, the Privy Council issued passports, although they were still signed by the
monarch until the reign of Charles II when the Secretary of State could sign them instead. The Secretary of State signed all passports in place of the monarch
from 1794 onwards, at which time formal records started to be kept.
</item 30>

<item 31>
Georgian era
The Georgian era is a period in British history from 1714 to , named after the Hanoverian kings George I, George II, George III and George IV. The sub-period
that is the Regency era is defined by the regency of George IV as Prince of Wales during the illness of his father George III. The definition of the Georgian
era is often extended to include the relatively short reign of William IV, which ended with his death in 1837.
</item 31>

<item 32>
Isabella of Valois, Duchess of Bourbon
Isabella of Valois, Duchess of Bourbon or "Isabella of France" (1313 – 26 July 1383), was a Petit Fille of France, and a daughter of Charles of Valois by his
third wife Mahaut of Châtillon. She was the wife of Peter I, Duke of Bourbon.
</item 32>

<item 33>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 33>

<item 34>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 34>

<item 35>
George VI
Albert assumed the regnal name "George VI" to emphasise continuity with his father and restore confidence in the monarchy. The beginning of George VI's reign
was taken up by questions surrounding his predecessor and brother, whose titles, style and position were uncertain. He had been introduced as "His Royal
Highness Prince Edward" for the abdication broadcast, but George VI felt that by abdicating and renouncing the succession Edward had lost the right to bear
royal titles, including "Royal Highness". In settling the issue, George's first act as king was to confer upon his brother the title and style "His Royal
Highness The Duke of Windsor", but the Letters Patent creating the dukedom prevented any wife or children from bearing royal styles. George VI was also forced
to buy from Edward the royal residences of Balmoral Castle and Sandringham House, as these were private properties and did not pass to George VI automatically.
Three days after his accession, on his 41st birthday, he invested his wife, the new queen consort, with the Order of the Garter.
</item 35>

<item 36>
Westminster Abbey
The abbey was restored to the Benedictines under the Catholic Mary I of England, but they were again ejected under Elizabeth I in 1559. In 1560, Elizabeth
re-established Westminster as a "Royal Peculiar" – a church of the Church of England responsible directly to the Sovereign, rather than to a diocesan bishop –
and made it the Collegiate Church of St Peter (that is, a non-cathedral church with an attached chapter of canons, headed by a dean.) The last of Mary's abbots
was made the first dean.
</item 36>

<item 37>
White Queen (Through the Looking-Glass)
White Queen Alice character Alice and the White Queen. Art by John Tenniel (1865) First appearance Through the Looking - Glass Created by Lewis Carroll
Portrayed by Anne Hathaway (Alice in Wonderland, Alice Through the Looking Glass) Emma Rigby (Once Upon a Time in Wonderland) Information Species Human Gender
Female Occupation Queen Spouse (s) White King Children Lily (a pawn) Nationality Looking - Glass Land
</item 37>

<item 38>
George VI
In May and June 1939, the King and Queen toured Canada and the United States. From Ottawa, the royal couple were accompanied throughout by Canadian Prime
Minister William Lyon Mackenzie King, to present themselves in North America as King and Queen of Canada. George was the first reigning monarch of Canada to
visit North America, although he had been to Canada previously as Prince Albert and as Duke of York. Both Governor General of Canada Lord Tweedsmuir and
Mackenzie King hoped that the King's presence in Canada would demonstrate the principles of the Statute of Westminster 1931, which gave full sovereignty to the
British Dominions. On 19 May, George VI personally accepted and approved the Letter of Credence of the new U.S. Ambassador to Canada, Daniel Calhoun Roper; gave
Royal Assent to nine parliamentary bills; and ratified two international treaties with the Great Seal of Canada. The official royal tour historian, Gustave
Lanctot, wrote "the Statute of Westminster had assumed full reality" and George gave a speech emphasising "the free and equal association of the nations of the
Commonwealth".
</item 38>

<item 39>
Lady Arbella Stuart
Lady Arbella Stuart (1575 – 25 September 1615) (or Arabella, or Stewart) was an English noblewoman who was considered a possible successor to Queen Elizabeth I
of England.
</item 39>

<item 40>
EastEnders
As of May 2018, Adam Woodyatt, Gillian Taylforth and Letitia Dean are the only members of the original cast remaining in the show, in their roles of Ian Beale,
Kathy Beale and Sharon Watts respectively. Ian Beale is the only character to have appeared continuously from the first episode without officially leaving, and
is the longest - serving character in EastEnders. Dot Cotton is the longest - serving female character in the show having served since 1985, whilst Pat Butcher
is the longest - serving former character, appearing from 1986 until 2012.
</item 40>

<item 41>
Shiranthi Rajapaksa
Shiranthi Wickremesinghe Rajapaksa is the wife of the sixth President of Sri Lanka, Mahinda Rajapaksa and was the First Lady of Sri Lanka from 2005 to 2015. She
is a professional in child psychology and pre-school education.
</item 41>

<item 42>
The White Princess (miniseries)
Goodall is the only actor appearing in both The White Queen and The White Princess. Amy Manson as Catherine ``Cathy ''Gordon, wife of Perkin Warbeck Adrian
Rawlins as John de la Pole, Duke of Suffolk, husband of Eliza de la Pole Vincent Regan as Jasper Tudor, the King's uncle Suki Waterhouse as Cecily of York, the
Queen's sister Joanne Whalley as Margaret, Duchess of Burgundy, the Queen's paternal aunt Andrew Whipp as Sir Richard Pole, husband of Maggie Plantagenet
Michelle Fairley as Margaret Beaufort, the King's mother
</item 42>

<item 43>
Queen Victoria
Victoria was pleased when Gladstone resigned in 1885 after his budget was defeated. She thought his government was "the worst I have ever had", and blamed him
for the death of General Gordon at Khartoum. Gladstone was replaced by Lord Salisbury. Salisbury's government only lasted a few months, however, and Victoria
was forced to recall Gladstone, whom she referred to as a "half crazy & really in many ways ridiculous old man". Gladstone attempted to pass a bill granting
Ireland home rule, but to Victoria's glee it was defeated. In the ensuing election, Gladstone's party lost to Salisbury's and the government switched hands
again.
</item 43>

<item 44>
Prince Albert Victor, Duke of Clarence and Avondale
Prince Albert Victor, Duke of Clarence and Avondale (Albert Victor Christian Edward; 8 January 1864 – 14 January 1892), was the eldest child of the Prince and
Princess of Wales (later King Edward VII and Queen Alexandra) and grandson of the reigning British monarch, Queen Victoria. From the time of his birth, he was
second in the line of succession to the British throne, but never became king because he died before his father and grandmother.
</item 44>

<item 45>
William Banting
In the early 19th century, the family business of William Banting of St. James’s Street, London, was among the most eminent companies of funeral directors in
Britain. As funeral directors to the Royal Household itself, the Banting family conducted the funerals of King George III in 1820, King George IV in 1830, the
Duke of Gloucester in 1834, the Duke of Wellington in 1852, Prince Albert in 1861, Prince Leopold in 1884, Queen Victoria in 1901, and King Edward VII in 1910.
The royal undertaking warrant for the Banting family eventually ended in 1928 with the retirement of William Westport Banting.
</item 45>

<item 46>
Elizabeth II
Despite the death of Queen Mary on 24 March, the coronation on 2 June 1953 went ahead as planned, as Mary had asked before she died. The ceremony in Westminster
Abbey, with the exception of the anointing and communion, was televised for the first time.[d] Elizabeth's coronation gown was embroidered on her instructions
with the floral emblems of Commonwealth countries: English Tudor rose; Scots thistle; Welsh leek; Irish shamrock; Australian wattle; Canadian maple leaf; New
Zealand silver fern; South African protea; lotus flowers for India and Ceylon; and Pakistan's wheat, cotton, and jute.
</item 46>

<item 47>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion. Under common law, the Crown
is inherited by a sovereign's children or by a childless sovereign's nearest collateral line. The Bill of Rights 1689 and the Act of Settlement 1701, restrict
succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that are in ``communion with the Church of England ''. Spouses of Roman
Catholics were disqualified from 1689 until the law was amended in 2015. Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 47>

<item 48>
Victorian era
Victorian era 1837 -- 1901 Queen Victoria by Bassano (1887) Preceded by Regency era Followed by Edwardian era Monarch Victoria Leader (s) Lord Melbourne Sir
Robert Peel Lord John Russell Lord Derby Lord Aberdeen Lord Palmerston Benjamin Disraeli William Ewart Gladstone Lord Salisbury Lord Rosebery
</item 48>

<item 49>
List of British monarchy records
The shortest - reigning monarch was Lady Jane Grey who ruled for 9 days from 6 July until 15 July 1553 (although she was only proclaimed queen by the Lords of
the Council on 10 July). Note: Jane's reign is disputed.
</item 49>

<item 50>
Queen Victoria
According to one of her biographers, Giles St Aubyn, Victoria wrote an average of 2,500 words a day during her adult life. From July 1832 until just before her
death, she kept a detailed journal, which eventually encompassed 122 volumes. After Victoria's death, her youngest daughter, Princess Beatrice, was appointed
her literary executor. Beatrice transcribed and edited the diaries covering Victoria's accession onwards, and burned the originals in the process. Despite this
destruction, much of the diaries still exist. In addition to Beatrice's edited copy, Lord Esher transcribed the volumes from 1832 to 1861 before Beatrice
destroyed them. Part of Victoria's extensive correspondence has been published in volumes edited by A. C. Benson, Hector Bolitho, George Earle Buckle, Lord
Esher, Roger Fulford, and Richard Hough among others.
</item 50>

<item 51>
John, King of England
The new peace would only last for two years; war recommenced in the aftermath of John's decision in August 1200 to marry Isabella of Angoulême. In order to
remarry, John first needed to abandon Isabel, Countess of Gloucester, his first wife; John accomplished this by arguing that he had failed to get the necessary
papal permission to marry Isabel in the first place – as a cousin, John could not have legally wed her without this. It remains unclear why John chose to marry
Isabella of Angoulême. Contemporary chroniclers argued that John had fallen deeply in love with Isabella, and John may have been motivated by desire for an
apparently beautiful, if rather young, girl. On the other hand, the Angoumois lands that came with Isabella were strategically vital to John: by marrying
Isabella, John was acquiring a key land route between Poitou and Gascony, which significantly strengthened his grip on Aquitaine.[nb 5]
</item 51>

<item 52>
Westminster Abbey
Since 1066, when Harold Godwinson and William the Conqueror were crowned, the coronations of English and British monarchs have been held there. There have been
at least 16 royal weddings at the abbey since 1100. Two were of reigning monarchs (Henry I and Richard II), although, before 1919, there had been none for some
500 years.
</item 52>

<item 53>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 53>

<item 54>
The White Princess (miniseries)
Jodie Comer as Elizabeth ``Lizzie ''of York, the Queen of England Rebecca Benson as Margaret`` Maggie'' Plantagenet, the Queen's paternal cousin, sister of
Teddy Jacob Collins - Levy as Henry VII, the King of England, Elizabeth's husband Kenneth Cranham as Bishop (later Cardinal) John Morton, a confidant of the
King's mother Essie Davis as Dowager Queen Elizabeth Woodville, the Queen's mother Rossy de Palma as Isabella I of Castile, the Queen of Castile Richard Dillane
as Thomas Stanley, Margaret Beaufort's husband Anthony Flanagan as Francis Lovell, a Yorkist supporter Patrick Gibson as Perkin Warbeck, a pretender to the
English crown and husband of Cathy Gordon Caroline Goodall as Cecily Neville, Duchess of York, the Queen's paternal grandmother. Goodall is the only actor
appearing in both The White Queen and The White Princess.
</item 54>

<item 55>
Elizabeth II
Elizabeth's only sibling, Princess Margaret, was born in 1930. The two princesses were educated at home under the supervision of their mother and their
governess, Marion Crawford. Lessons concentrated on history, language, literature and music. Crawford published a biography of Elizabeth and Margaret's
childhood years entitled The Little Princesses in 1950, much to the dismay of the royal family. The book describes Elizabeth's love of horses and dogs, her
orderliness, and her attitude of responsibility. Others echoed such observations: Winston Churchill described Elizabeth when she was two as "a character. She
has an air of authority and reflectiveness astonishing in an infant." Her cousin Margaret Rhodes described her as "a jolly little girl, but fundamentally
sensible and well-behaved".
</item 55>

<item 56>
Queen Victoria
Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in
Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed
inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African
war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but
sadness & horrors of one kind & another."
</item 56>

<item 57>
Edward VIII
Edward was born on 23 June 1894 at White Lodge, Richmond Park, on the outskirts of London during the reign of his great-grandmother Queen Victoria. He was the
eldest son of the Duke and Duchess of York (later King George V and Queen Mary). His father was the son of the Prince and Princess of Wales (later King Edward
VII and Queen Alexandra). His mother was the eldest daughter of the Duke and Duchess of Teck (Francis and Mary Adelaide). At the time of his birth, he was third
in the line of succession to the throne, behind his grandfather and father.
</item 57>

<item 58>
Princess Louise Margaret of Prussia
Princess Louise Margaret of Prussia (Louise Margaret Alexandra Victoria Agnes; later Duchess of Connaught and Strathearn; 25 July 1860 – 14 March 1917) was a
German princess, and later a member of the British Royal Family, the wife of Prince Arthur, Duke of Connaught and Strathearn. She also served as the Viceregal
Consort of Canada, when her husband served as the Governor General of Canada from 1911 to 1916. King Carl XVI Gustaf of Sweden and Queens Margrethe II of
Denmark and Anne-Marie of Greece are among her great-grandchildren.
</item 58>

<item 59>
List of English monarchs
This list of kings and queens of the Kingdom of England begins with Alfred the Great, King of Wessex, one of the petty kingdoms to rule a portion of modern
England. Alfred styled himself King of the Anglo - Saxons and while he was not the first king to lay claim to rule all of the English, his rule represents the
first unbroken line of Kings to rule the whole of England, the House of Wessex. The last monarch of a distinct kingdom of England was Queen Anne, who became
Queen of Great Britain when England merged with Scotland to form a union in 1707. For monarchs after Queen Anne, see List of British monarchs.
</item 59>

<item 60>
Isabel Stuart
Isabel Stuart (28 August 1676 – 2 March 1681), also called Isabella, was a daughter of the future King James II of England and his second wife, Mary of Modena.
</item 60>

<item 61>
Glorious Revolution
The Revolution permanently ended any chance of Catholicism becoming re-established in England. For British Catholics its effects were disastrous both socially
and politically: Catholics were denied the right to vote and sit in the Westminster Parliament for over a century; they were also denied commissions in the
army, and the monarch was forbidden to be Catholic or to marry a Catholic, this latter prohibition remaining in force until 2015. The Revolution led to limited
tolerance for Nonconformist Protestants, although it would be some time before they had full political rights. It has been argued, mainly by Whig historians,
that James's overthrow began modern English parliamentary democracy: the Bill of Rights 1689 has become one of the most important documents in the political
history of Britain and never since has the monarch held absolute power.
</item 61>

<item 62>
Marie Anne de Bourbon
Marie Anne de Bourbon, "Légitimée de France" (2 October 1666 – 3 May 1739) was the eldest legitimised daughter ("fille légitimée de France") of King Louis XIV
of France and his mistress Louise de La Vallière. At the age of thirteen, she was married to Louis Armand de Bourbon, Prince of Conti and as such was the
Princess of Conti by marriage. Her father's favourite daughter, Marie Anne was widowed in 1685 aged 19. She never married again and had no children. Following
her mother's retirement to a convent, Marie Anne continued to reside at her father's court and was later her mother's heiress. She later became the Duchess of
La Vallière in her own right.
</item 62>

<item 63>
Queen Victoria
Through Victoria's reign, the gradual establishment of a modern constitutional monarchy in Britain continued. Reforms of the voting system increased the power
of the House of Commons at the expense of the House of Lords and the monarch. In 1867, Walter Bagehot wrote that the monarch only retained "the right to be
consulted, the right to encourage, and the right to warn". As Victoria's monarchy became more symbolic than political, it placed a strong emphasis on morality
and family values, in contrast to the sexual, financial and personal scandals that had been associated with previous members of the House of Hanover and which
had discredited the monarchy. The concept of the "family monarchy", with which the burgeoning middle classes could identify, was solidified.
</item 63>

<item 64>
Esther
Esther Queen of Persia Queen Esther (1879) by Edwin Long Queen of Persia Reign c. 479 -- c. 465 BC Coronation c. 479 Predecessor Vashti Hadassah c. 492 BC
Achaemenid Empire Burial Hamadan, Iran Spouse King Xerxes I of Persia House Persia Father Abihail (biological), Mordecai (adoptive) Religion Judaism
</item 64>

<item 65>
Maria Luisa of Savoy
Maria Luisa of Savoy (Maria Luisa Gabriella; 17 September 1688 – 14 February 1714) was a queen consort of Spain by marriage to Philip V of Spain. She acted as
Regent of Spain during the absence of her spouse from 1702 until 1703, and had great influence over him as his adviser, while she was herself in turn influenced
by the Princesse des Ursins.
</item 65>

<item 66>
Buckingham Palace
When paying a state visit to Britain, foreign heads of state are usually entertained by the Queen at Buckingham Palace. They are allocated a large suite of
rooms known as the Belgian Suite, situated at the foot of the Minister's Staircase, on the ground floor of the north-facing Garden Wing. The rooms of the suite
are linked by narrow corridors, one of them is given extra height and perspective by saucer domes designed by Nash in the style of Soane. A second corridor in
the suite has Gothic influenced cross over vaulting. The Belgian Rooms themselves were decorated in their present style and named after Prince Albert's uncle
Léopold I, first King of the Belgians. In 1936, the suite briefly became the private apartments of the palace when they were occupied by King Edward VIII.
</item 66>

<item 67>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 67>

<item 68>
Bridget of York
Bridget of York (10 November 1480 – 1517) was an English princess, the tenth child and seventh daughter of Edward IV of England and Queen Elizabeth Woodville.
</item 68>

<item 69>
Parliament
In the United Kingdom, Parliament consists of the House of Commons, the House of Lords, and the Monarch. The House of Commons is composed of 650 (soon to be
600) members who are directly elected by British citizens to represent single - member constituencies. The leader of a Party that wins more than half the seats,
or less than half but is able to gain the support of smaller parties to achieve a majority in the house is invited by the Monarch to form a government. The
House of Lords is a body of long - serving, unelected members: Lords Temporal - 92 of whom inherit their titles (and of whom 90 are elected internally by
members of the House to lifetime seats), 588 of whom have been appointed to lifetime seats, and Lords Spiritual - 26 bishops, who are part of the house while
they remain in office.
</item 69>

<item 70>
Canada
The direct participation of the monarch and the governor general in areas of governance is limited. In practice, their use of the executive powers is directed
by the Cabinet, a committee of ministers of the Crown responsible to the elected House of Commons of Canada and chosen and headed by the prime minister (at
present Justin Trudeau), the head of government. The governor general or monarch may, though, in certain crisis situations exercise their power without
ministerial advice. To ensure the stability of government, the governor general will usually appoint as prime minister the individual who is the current leader
of the political party that can obtain the confidence of a plurality in the House of Commons. The Prime Minister's Office (PMO) is thus one of the most powerful
institutions in government, initiating most legislation for parliamentary approval and selecting for appointment by the Crown, besides the aforementioned, the
governor general, lieutenant governors, senators, federal court judges, and heads of Crown corporations and government agencies. The leader of the party with
the second-most seats usually becomes the leader of Her Majesty's Loyal Opposition and is part of an adversarial parliamentary system intended to keep the
government in check.
</item 70>

<item 71>
Prime minister
Bahrain's prime minister, Sheikh Khalifah bin Sulman Al Khalifah has been in the post since 1970, making him the longest serving non-elected prime minister.
</item 71>

<item 72>
Finances of the British royal family
The British royal family is financed by the hereditary revenues of the Crown. The British Parliament uses a percentage of the Crown Estate, a part of the
Crown's hereditary revenues belonging to the sovereign that is placed at the disposal of the House of Commons, to meet the costs of the sovereign's official
expenditures. This includes the costs of the upkeep of the various royal residences, staffing, travel and state visits, public engagements, and official
entertainment. Other sources of income include revenues from the Duchies of Lancaster and Cornwall, a parliamentary annuity, and income from private
investments. The Keeper of the Privy Purse is Head of the Privy Purse and Treasurer's Office and has overall responsibility for the management of the
sovereign's financial affairs.
</item 72>

<item 73>
List of WWE Women's Champions
The Fabulous Moolah's first reign is the longest reign, and is officially recognized to be 10,170 days, due to WWE not recognizing title changes between 1956
and 1984 (her first reign's real number is 3,651 days, which is still the longest reign). Moolah technically also has the most reigns at 8, but since the WWE
does not recognize the title changes between 1956 and 1984, Moolah only has 4 reigns and Trish Stratus has the most reigns with 7. Mickie James has the shortest
reign with 1 hour. Wendi Richter is the youngest champion at the age of 22 years and 10 months, and Moolah is the oldest at the age of 76 years and 106 days.
Bertha Faye is the heaviest champion and The Kat is the lightest champion. Chyna is the only undefeated champion. The final champion was Layla, in her first and
only reign.
</item 73>

<item 74>
Elizabeth Alexeievna (Louise of Baden)
Princess Louise came to Russia in November 1792, when she was chosen by Empress Catherine II of Russia as a bride for her eldest grandson, Grand Duke Alexander
Pavlovich of Russia, the future Tsar Alexander I. Louise converted to the Orthodox Church, took the title of Grand Duchess of Russia and traded the name Louise
Maria for Elizabeth Alexeievna. She married Alexander on 28 September 1793, when he was fifteen and she was fourteen. Initially the marriage was happy.
Elizabeth was beautiful, but shy and withdrawn. She had two daughters, but both died in early childhood. During the reign of her father-in-law, Tsar Paul I,
Elizabeth supported her husband's policies and she was with him on the night of Paul’s assassination.
</item 74>

<item 75>
Westminster Abbey
Since the coronations in 1066 of both King Harold and William the Conqueror, coronations of English and British monarchs were held in the abbey. In 1216, Henry
III was unable to be crowned in London when he first came to the throne, because the French prince Louis had taken control of the city, and so the king was
crowned in Gloucester Cathedral. This coronation was deemed by the Pope to be improper, and a further coronation was held in the abbey on 17 May 1220. The
Archbishop of Canterbury is the traditional cleric in the coronation ceremony.[citation needed]
</item 75>

<item 76>
Buckingham Palace
Various owners leased it from royal landlords and the freehold was the subject of frenzied speculation during the 17th century. By then, the old village of Eye
Cross had long since fallen into decay, and the area was mostly wasteland. Needing money, James I sold off part of the Crown freehold but retained part of the
site on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk. (This is at the northwest corner of today's palace.) Clement
Walker in Anarchia Anglicana (1649) refers to "new-erected sodoms and spintries at the Mulberry Garden at S. James's"; this suggests it may have been a place of
debauchery. Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.
</item 76>

<item 77>
Mercedes of Orléans
Maria de las Mercedes of Orléans (24 June 1860 – 26 June 1878) was Queen of Spain as the first wife of King Alfonso XII. She was born in Madrid, the daughter of
Antoine of Orléans, Duke of Montpensier, and of Infanta Luisa Fernanda of Spain.
</item 77>

<item 78>
List of WWE Champions
The championship is generally contested in professional wrestling matches, in which participants execute scripted finishes rather than contend in direct
competition. Some reigns were held by champions using a ring name, while others use their real name. The first champion was Buddy Rogers, who won the
championship in 1963. The champion with the single longest reign is Bruno Sammartino with a reign of 2,803 days, while the record for longest combined reign is
also held by Sammartino at 4,040. The current champion is AJ Styles, who is in his second reign. He won the championship by defeating Jinder Mahal on SmackDown
in Manchester, England on November 7, 2017.
</item 78>

<item 79>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 79>

<item 80>
Mary of Lancaster
Mary of Lancaster, Baroness Percy (1320 – 1 September 1362), was the youngest surviving child of Henry, 3rd Earl of Lancaster by his wife Maud Chaworth. Through
her father, she was a great-granddaughter of Henry III of England.
</item 80>

<item 81>
Princess Pei
Princess Pei (裴王后, personal name unknown) (died 354) was the wife of the Chinese state Former Liang's ruler Zhang Chonghua. Very little is known about her,
including when Zhang Chonghua made her his princess. After Zhang Chonghua's death in 353, Zhang Chonghua's brother Zhang Zuo served as regent, and in early 354,
he formally took over the role of ruler, with the approval of the mother of Zhang Chonghua, Princess Dowager Ma (who was said to have had an affair with him).
He then, for reasons unknown, executed Princess Pei.
</item 81>

<item 82>
List of monarchs in Britain by length of reign
Queen Elizabeth II became the longest - reigning British monarch on 9 September 2015 when she surpassed the reign of her great - great - grandmother Victoria.
On 6 February 2017 she became the first British monarch to celebrate a sapphire jubilee, commemorating 65 years on the throne.
</item 82>

<item 83>
Hundred Years' War
Hundred Years' War Clockwise, from top left: The Battle of La Rochelle, The Battle of Agincourt, The Battle of Patay, Joan of Arc at the Siege of Orléans Date
24 May 1337 -- 19 October 1453 Location France, the Low Countries, Great Britain, Iberian peninsula Result French victory House of Valois retains the French
throne English claims to the French throne de facto abandoned Strengthening of the French monarchy Rise of nationalistic identities in England and France
Decline of chivalry Decline of feudalism Territorial changes France acquired the English continental possessions England retained ownership of the Channel
Islands and Calais Belligerents Kingdom of France County of Flanders Duchy of Burgundy Duchy of Brittany Kingdom of Scotland Kingdom of Bohemia Duchy of
Lorraine Republic of Genoa Crown of Castile Crown of Aragon Kingdom of Majorca Avignon Papacy Kingdom of England Principality of Wales Duchy of Aquitaine
English Kingdom of France Duchy of Brittany Duchy of Burgundy County of Flanders County of Hainaut Kingdom of Portugal Kingdom of Navarre Papal States
Commanders and leaders Philip VI (1337 - 1350)
</item 83>

<item 84>
George V
George V (George Frederick Ernest Albert; 3 June 1865 -- 20 January 1936) was King of the United Kingdom and the British Dominions, and Emperor of India, from 6
May 1910 until his death in 1936.
</item 84>

<item 85>
Elizabeth II
Elizabeth gave birth to her first child, Prince Charles, on 14 November 1948. One month earlier, the King had issued letters patent allowing her children to use
the style and title of a royal prince or princess, to which they otherwise would not have been entitled as their father was no longer a royal prince. A second
child, Princess Anne, was born in 1950.
</item 85>

<item 86>
Elizabeth II
When her father died in February 1952, she became Head of the Commonwealth and queen regnant of seven independent Commonwealth countries: the United Kingdom,
Canada, Australia, New Zealand, South Africa, Pakistan, and Ceylon. She has reigned through major constitutional changes, such as devolution in the United
Kingdom, Canadian patriation, and the decolonisation of Africa. Between 1956 and 1992, the number of her realms varied as territories gained independence and
realms, including South Africa, Pakistan, and Ceylon (renamed Sri Lanka), became republics. Her many historic visits and meetings include a state visit to the
Republic of Ireland and visits to or from five popes. Significant events have included her coronation in 1953 and the celebrations of her Silver, Golden, and
Diamond Jubilees in 1977, 2002, and 2012 respectively. In 2017, she became the first British monarch to reach a Sapphire Jubilee. She is the longest - lived and
longest - reigning British monarch as well as the world's longest - reigning queen regnant and female head of state, the oldest and longest - reigning current
monarch and the longest - serving current head of state.
</item 86>

<item 87>
Bank of England £5 note
with Britannia on the front Series C 21 February 1963 1971 31 August 1973 Blue 140 × 85 mm Front: Queen Elizabeth II Back: Seated Britannia First £5 note to
carry portrait of monarch Series D 11 November 1971 29 November 1991 Predominantly blue 145 × 78 mm Front: Queen Elizabeth II Back: Duke of Wellington Series E
7 June 1990 July 2002 21 November 2003 Multicoloured (predominantly turquoise - blue) 135 × 70 mm Front: Queen Elizabeth II Back: George Stephenson Notes issued
from March 1993 featured the denomination symbol ``£5 ''in bolder colours Series E (variant) 21 May 2002 2016 5 May 2017 Multicoloured (predominantly green) 135
× 70 mm Front: Queen Elizabeth II Back: Elizabeth Fry Series G (polymer) 13 September 2016 Multicoloured (greeny - blue) 125 × 65 mm Front: Queen Elizabeth II
Back: Winston Churchill First Bank of England note in polymer
</item 87>

<item 88>
Elizabeth II
Elizabeth II (Elizabeth Alexandra Mary; born 21 April 1926) has been Queen of the United Kingdom, Canada, Australia, and New Zealand since 6 February 1952.
Additionally, she is Head of the Commonwealth and Queen of 12 countries that have become independent since her accession: Jamaica, Barbados, the Bahamas,
Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.
</item 88>

<item 89>
Hundred Years' War
The Hundred Years' War was a series of conflicts waged from 1337 to 1453 by the House of Plantagenet, rulers of the Kingdom of England, against the House of
Valois, rulers of the Kingdom of France, over the succession to the French throne. Each side drew many allies into the war. It was one of the most notable
conflicts of the Middle Ages, in which five generations of kings from two rival dynasties fought for the throne of the largest kingdom in Western Europe. The
war marked both the height of chivalry and its subsequent decline, and the development of strong national identities in both countries.
</item 89>

<item 90>
Louise, Princess Royal
Louise, Princess Royal and Duchess of Fife (Louise Victoria Alexandra Dagmar; 20 February 1867 – 4 January 1931) was the third child and the eldest daughter of
the British king Edward VII and Alexandra of Denmark; she was a younger sister of George V. She was the eldest granddaughter of Christian IX of Denmark. In
1905, her father gave her the title of Princess Royal, which is usually bestowed on the eldest daughter of the British monarch if there is no living holder
(e.g. the monarch's sister, designated in the previous reign).
</item 90>

<item 91>
Queen Victoria
Victoria married her first cousin, Prince Albert of Saxe-Coburg and Gotha, in 1840. Their nine children married into royal and noble families across the
continent, tying them together and earning her the sobriquet "the grandmother of Europe". After Albert's death in 1861, Victoria plunged into deep mourning and
avoided public appearances. As a result of her seclusion, republicanism temporarily gained strength, but in the latter half of her reign her popularity
recovered. Her Golden and Diamond Jubilees were times of public celebration.
</item 91>

<item 92>
List of Canadian monarchs
Listed here are the monarchs who reigned over the French and British colonies of Canada, followed by the British Dominion of Canada, and finally the present -
day sovereign state of Canada. The date of the first claim by a monarch over Canada varies, with most sources giving the year as 1497, when John Cabot made
landfall somewhere on the North American coast (likely either modern - day Newfoundland or Nova Scotia), and claimed the land for England on behalf of King
Henry VII. However, some sources instead put this date at 1534 when the word ``Canada ''was first used to refer to the French colony of Canada, which was
founded in the name of King Francis I. Monarchical governance subsequently evolved under a continuous succession of French, British, and eventually uniquely
Canadian sovereigns. Since the first claim by Henry VII, there have been 33 sovereigns of Canada, including two sets of co-sovereigns.
</item 92>

<item 93>
Saint Helena
Executive authority in Saint Helena is vested in Queen Elizabeth II and is exercised on her behalf by the Governor of Saint Helena. The Governor is appointed by
the Queen on the advice of the British government. Defence and Foreign Affairs remain the responsibility of the United Kingdom.
</item 93>

<item 94>
Westminster Abbey
Westminster Abbey is a collegiate church governed by the Dean and Chapter of Westminster, as established by Royal charter of Queen Elizabeth I in 1560, which
created it as the Collegiate Church of St Peter Westminster and a Royal Peculiar under the personal jurisdiction of the Sovereign. The members of the Chapter
are the Dean and four canons residentiary, assisted by the Receiver General and Chapter Clerk. One of the canons is also Rector of St Margaret's Church,
Westminster, and often holds also the post of Chaplain to the Speaker of the House of Commons.
</item 94>

<item 95>
Mary II of England
13 February 1689 – 28 December 1694: Her Majesty The QueenThe joint style of William III and Mary II was "William and Mary, by the Grace of God, King and Queen
of England, France and Ireland, Defenders of the Faith, etc." when they ascended the English throne. From 11 April 1689—when the Estates of Scotland recognised
them as sovereigns—the royal couple used the style "William and Mary, by the Grace of God, King and Queen of England, Scotland, France and Ireland, Defenders of
the Faith, etc.".
</item 95>

<item 96>
Wedding dress of Princess Elizabeth
The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh on 20 November 1947 in
Westminster Abbey. Given the rationing of clothing at the time, she still had to purchase the material using ration coupons. The dress was designed by Norman
Hartnell. Hartnell's signature was said to be embroidery, and he enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain,
lustrous silks". The dress was made of soft Damascus Prokar, with a high neckline, tailored bodice and a short train.
</item 96>

<item 97>
Elizabeth II
Elizabeth's many historic visits and meetings include a state visit to the Republic of Ireland and reciprocal visits to and from the Pope. She has seen major
constitutional changes, such as devolution in the United Kingdom, Canadian patriation, and the decolonisation of Africa. She has also reigned through various
wars and conflicts involving many of her realms. She is the world's oldest reigning monarch as well as Britain's longest-lived. In 2015, she surpassed the reign
of her great-great-grandmother, Queen Victoria, to become the longest-reigning British head of state and the longest-reigning queen regnant in world history.
</item 97>

<item 98>
Queen Victoria
At the start of her reign Victoria was popular, but her reputation suffered in an 1839 court intrigue when one of her mother's ladies-in-waiting, Lady Flora
Hastings, developed an abdominal growth that was widely rumoured to be an out-of-wedlock pregnancy by Sir John Conroy. Victoria believed the rumours. She hated
Conroy, and despised "that odious Lady Flora", because she had conspired with Conroy and the Duchess of Kent in the Kensington System. At first, Lady Flora
refused to submit to a naked medical examination, until in mid-February she eventually agreed, and was found to be a virgin. Conroy, the Hastings family and the
opposition Tories organised a press campaign implicating the Queen in the spreading of false rumours about Lady Flora. When Lady Flora died in July, the
post-mortem revealed a large tumour on her liver that had distended her abdomen. At public appearances, Victoria was hissed and jeered as "Mrs. Melbourne".
</item 98>

<item 99>
Louise Élisabeth d'Orléans
Louise Élisabeth d'Orléans was one of the seven daughters of Philippe II, Duke of Orléans, and his wife, Françoise Marie de Bourbon. Her mother was a
legitimised daughter of Louis XIV of France and his mistress, Madame de Montespan. She was known as Élisabeth. As a member of the reigning House of Bourbon,
Élisabeth was a "princesse du sang".
</item 99>

<item 100>
Crown Jewels of the United Kingdom
The Crown Jewels of the United Kingdom, originally the Crown Jewels of England, are 140 royal ceremonial objects kept in the Tower of London, which include the
regalia and vestments worn by British kings and queens at their coronations.
</item 100>
=== END ITEM id=cc9485737c346387 ===
