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

=== ITEM id=548ac541e284c43f ===
Gold sentences and facts:
Sentence 0: The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing urban middle-class, under the long leadership of William Ewart Gladstone.
  Fact 0.0: The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century.
  Fact 0.1: In the late 1820s, disputes over political reform broke up the Pittite grouping.
  Fact 0.2: A government led by the Duke of Wellington collapsed amidst dire election results.
  Fact 0.3: Following this disaster, Robert Peel set about assembling a new coalition of forces.
  Fact 0.4: Peel issued the Tamworth Manifesto in 1834.
  Fact 0.5: The Tamworth Manifesto set out the basic principles of Conservatism.
  Fact 0.6: The basic principles of Conservatism include the necessity of reform in specific cases in order to survive.
  Fact 0.7: The basic principles of Conservatism include an opposition to unnecessary change.
  Fact 0.8: The Tamworth Manifesto warned that unnecessary change could lead to 'a perpetual vortex of agitation'.
  Fact 0.9: The Whigs, free trade Tory followers of Robert Peel, and independent Radicals formed the Liberal Party under Lord Palmerston in 1859.
  Fact 0.10: The Liberal Party transformed into a party of the growing urban middle-class under the long leadership of William Ewart Gladstone.
Sentence 1: Peel was the second son of Arthur Peel, 1st Viscount Peel, Speaker of the House of Commons and the youngest son of Prime Minister Sir Robert Peel, Bt. His mother was Adelaide, daughter of William Stratford Dugdale. Peel sat as Member of Parliament for Uxbridge bretween 1918 and 1922. He was also a Colonel in the British Army. In 1936 he was created a Baronet, of Eyeworth in the County of Bedford.
  Fact 1.0: Peel was the second son of Arthur Peel, 1st Viscount Peel.
  Fact 1.1: Arthur Peel was Speaker of the House of Commons.
  Fact 1.2: Arthur Peel was the youngest son of Prime Minister Sir Robert Peel, Bt.
  Fact 1.3: Peel's mother was Adelaide, daughter of William Stratford Dugdale.
  Fact 1.4: Peel sat as Member of Parliament for Uxbridge between 1918 and 1922.
  Fact 1.5: Peel was also a Colonel in the British Army.
  Fact 1.6: In 1936 Peel was created a Baronet, of Eyeworth in the County of Bedford.

Retrieved items:
<item 1>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 1>

<item 2>
David Bowden
Bowden was born in England, educated at Newcastle Boys' High School and ordained in 1960. He began his ordained ministry with curacies in Armidale and West
Tamworth. He was the incumbent at Warialda, Savona (New York, United States), Berkeley (California), Glen Innes and Terrigal. He was Archdeacon of the Central
Coast from 1985 to 1992; and of Newcastle until his ordination to the episcopate.
</item 2>

<item 3>
John, King of England
The new peace would only last for two years; war recommenced in the aftermath of John's decision in August 1200 to marry Isabella of Angoulême. In order to
remarry, John first needed to abandon Isabel, Countess of Gloucester, his first wife; John accomplished this by arguing that he had failed to get the necessary
papal permission to marry Isabel in the first place – as a cousin, John could not have legally wed her without this. It remains unclear why John chose to marry
Isabella of Angoulême. Contemporary chroniclers argued that John had fallen deeply in love with Isabella, and John may have been motivated by desire for an
apparently beautiful, if rather young, girl. On the other hand, the Angoumois lands that came with Isabella were strategically vital to John: by marrying
Isabella, John was acquiring a key land route between Poitou and Gascony, which significantly strengthened his grip on Aquitaine.[nb 5]
</item 3>

<item 4>
Barbara Wootton, Baroness Wootton of Abinger
Barbara Wootton, Baroness Wootton of Abinger CH (14 April 1897 – 11 July 1988) was a British sociologist and criminologist. She was one of the first four life
peers appointed under the Life Peerages Act 1958. She was President of the British Sociological Association from 1959 to 1964.
</item 4>

<item 5>
Queen Victoria
In 1839, Melbourne resigned after Radicals and Tories (both of whom Victoria detested) voted against a bill to suspend the constitution of Jamaica. The bill
removed political power from plantation owners who were resisting measures associated with the abolition of slavery. The Queen commissioned a Tory, Sir Robert
Peel, to form a new ministry. At the time, it was customary for the prime minister to appoint members of the Royal Household, who were usually his political
allies and their spouses. Many of the Queen's ladies of the bedchamber were wives of Whigs, and Peel expected to replace them with wives of Tories. In what
became known as the bedchamber crisis, Victoria, advised by Melbourne, objected to their removal. Peel refused to govern under the restrictions imposed by the
Queen, and consequently resigned his commission, allowing Melbourne to return to office.
</item 5>

<item 6>
Virginia Dare
Virginia Dare (born August 18, 1587, date of death unknown) was the first English child born in a New World English overseas possession, and was named after the
territory of Virginia, her birthplace. Her parents were Ananias Dare and Eleanor White (also spelled Ellinor or Elyonor).
</item 6>

<item 7>
Testament of Youth
Testament of Youth is the first instalment, covering 1900–1925, in the memoir of Vera Brittain (1893–1970). It was published in 1933. Brittain's memoir
continues with "Testament of Experience", published in 1957, and encompassing the years 1925–1950. Between these two books comes "Testament of Friendship"
(published in 1940), which is essentially a memoir of Brittain's close colleague and friend Winifred Holtby. A final segment of memoir, to be called "Testament
of Faith" or "Testament of Time", was planned by Brittain but remained unfinished at her death.
</item 7>

<item 8>
Mary of Lancaster
Mary of Lancaster, Baroness Percy (1320 – 1 September 1362), was the youngest surviving child of Henry, 3rd Earl of Lancaster by his wife Maud Chaworth. Through
her father, she was a great-granddaughter of Henry III of England.
</item 8>

<item 9>
Jamie Ward
Jamie John Ward (born 12 May 1986) is an English-born Northern Irish professional footballer who plays as a striker or a winger. Born in Birmingham he began his
career with his home-town club Aston Villa but failed to break into the first team and following a spell on loan at Stockport County he joined Torquay United.
From there Ward had signed first for Chesterfield and then Sheffield United before joining Derby County in 2011 and later Nottingham Forest in 2015. Qualifying
through his grandfather, he plays for the Northern Ireland national team.
</item 9>

<item 10>
Mildrith
Mildrith was the daughter of King Merewalh of Magonsaete, a sub-kingdom of Mercia, and Domne Eafe (also sometimes named as Saint Eormenburga), herself the great
granddaughter of King Æthelberht of Kent, and as such appearing in the so-called Kentish Royal Legend.
</item 10>

<item 11>
Rosa Maltoni
Rosa Maltoni (married Mussolini; 22 April 1858 - 19 February 1905) was the mother of Italian Fascist founder and leader Benito Mussolini. Maltoni was a Catholic
schoolteacher who married Alessandro Mussolini. After Benito, Rosa had three more children, Arnaldo, Laura, and Edvige. She died of meningitis in 1905.
</item 11>

<item 12>
Charles Goring, 2nd Earl of Norwich
Charles Goring, 2nd Earl of Norwich (1615 – 3 March 1671) was an English soldier and aristocrat, the second son of Sir George Goring. Like his father and
brother, he fought for the King in the English Civil War, being colonel of a regiment of horse at the Battle of Langport in 1645. After the death of his elder
brother, General Lord Goring in 1658, he was styled Lord Goring. He married Alice, relict of Thomas Baker esquire of Forest House (afterwards named Goring
House), in Leyton, Essex, the eldest daughter of Robert Leman of Brightwell, Suffolk in 1659, and inherited his father's estate and titles in 1663. The 2nd Earl
died without issue in 1671 and all his titles became extinct. His tomb is in the Parish Church of St Mary the Virgin, Leyton, then in the county of Essex.
</item 12>

<item 13>
Ted Howard (politician)
Edwin John (Ted) Howard (18 June 1868 – 26 April 1939) was a New Zealand politician of the Labour Party, and the father of cabinet minister Mabel Howard. He had
been a prominent member of the New Zealand Socialist Party, a precursor to the Labour Party.
</item 13>

<item 14>
Jack Thomas Counter
He was 19 years old, and a private in the 1st Battalion, The King's (Liverpool) Regiment, British Army during the First World War when the following deed took
place for which he was awarded the VC.
</item 14>

<item 15>
Thomas Roe
In 1614, Roe was elected Member of Parliament for Tamworth. From 1615 to 1618, he was ambassador to the court at Agra, India, of the Great Mughal Ruler,
Jahangir. The principal object of the mission was to obtain protection for the East India Company `s factory at Surat. At the Mughal court, Roe allegedly became
a favorite of Jahangir and may have been his drinking partner. This greatly enhanced Roe's status with the Mughals. His journal was a valuable source of
information for the reign of Jahangir.
</item 15>

<item 16>
Hammer the Toff
Hammer the Toff is a 1952 British crime film directed by Maclean Rogers and starring John Bentley and Patricia Dainton. The film was based on the 1947 novel of
the same name by John Creasey, the 17th in the series featuring upper-class sleuth Richard Rollison, also known as "The Toff". This film and another Toff
adaptation "Salute the Toff" were shot back-to-back at Nettlefold Studios in the summer of 1951 with identical production credits and many of the same actors.
"Hammer the Toff" was issued to cinemas in March 1952 as the sequel to "Salute the Toff". There would be no further entries in the series of films. Although it
was once considered lost, appearing on the British Film Institute's "75 Most Wanted" list of missing British feature films, it was released on DVD in March
2016. It was produced by Ernest G Roy Ernest G. Roy
</item 16>

<item 17>
Political party
The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this
grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new
coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform
in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade
Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing
urban middle-class, under the long leadership of William Ewart Gladstone.
</item 17>

<item 18>
Bryton James
Bryton Eric McClure (born August 17, 1986), also credited as Bryton James and Bryton, is an American actor, voice artist and singer. As a child actor, he played
Richie Crawford on the ABC / CBS sitcom, Family Matters. He currently plays Devon Hamilton on the CBS soap opera The Young and the Restless.
</item 18>

<item 19>
William Yates Peel
Peel was the second son of Sir Robert Peel, 1st Baronet, and his first wife Ellen (née Yates). He was the younger brother of Prime Minister Sir Robert Peel, 2nd
Baronet, and the elder brother of Jonathan Peel. He was educated at Harrow and St John's College, Cambridge. Peel sat as Member of Parliament for Bossiney from
1817 to 1818, for Tamworth from 1818 to 1830, 1835 to 1837 and in 1847, for Yarmouth from 1830 to 1831 and for Cambridge University from 1831 to 1832 and served
under the Duke of Wellington as Under-Secretary of State for the Home Department from 1828 to 1830 and as a Lord of the Treasury under Wellington in 1830 and
again under his brother Sir Robert Peel from 1834 to 1835. In 1834 he was admitted to the Privy Council.
</item 19>

<item 20>
Tony Blair
Anthony Charles Lynton Blair (born 6 May 1953) is a British politician who served as Prime Minister of the United Kingdom from 1997 to 2007 and Leader of the
Labour Party from 1994 to 2007. He is the most recent British Labour Party leader to have won a general election.
</item 20>

<item 21>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 21>

<item 22>
Harold Owen
(William) Harold Owen (5 September 1897 - 26 November 1971) was the younger brother and biographer of the English poet and soldier, Wilfred Owen. He was born at
the home of his paternal grandparents in Canon Street, Shrewsbury, Shropshire, where his parents and older siblings then lodged before his father moved on
promotion to a station master's post at Birkenhead in 1898.
</item 22>

<item 23>
Dave Sharp
Dave Sharp (born 28 January 1959) is an English guitarist who co-founded, along with Mike Peters, the Welsh punk/new wave band The Alarm.
</item 23>

<item 24>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 24>

<item 25>
Bridget of York
Bridget of York (10 November 1480 – 1517) was an English princess, the tenth child and seventh daughter of Edward IV of England and Queen Elizabeth Woodville.
</item 25>

<item 26>
Sidney Peel
Peel was the second son of Arthur Peel, 1st Viscount Peel, Speaker of the House of Commons and the youngest son of Prime Minister Sir Robert Peel, Bt. His
mother was Adelaide, daughter of William Stratford Dugdale. Peel sat as Member of Parliament for Uxbridge bretween 1918 and 1922. He was also a Colonel in the
British Army. In 1936 he was created a Baronet, of Eyeworth in the County of Bedford.
</item 26>

<item 27>
Ebenezer Child
Child was an American composer and compiler of sacred music in the early nineteenth century. He was also a farmer and town official in Vermont.
</item 27>

<item 28>
The Machine Gunners
The Machine Gunners is a children's historical novel by Robert Westall, published by Macmillan in 1975. Set in northeastern England shortly after the Battle of
Britain (February 1941), it features children who find a crashed German aircraft with a machine gun and ammunition; they build a fortress and capture and
imprison a German gunner. The author also wrote a play based on the book, and others have adapted it for television and radio. A sequel, "Fathom Five", set two
years later, was published in 1979.
</item 28>

<item 29>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 29>

<item 30>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 30>

<item 31>
This Misery of Boots
This Misery of Boots is a 1907 political tract by H. G. Wells advocating socialism. Published by the Fabian Society, "This Misery of Boots" is the expansion of
a 1905 essay with the same name. Its five chapters condemn private property in land and means of production and calls for their expropriation by the state "not
for profit, but for service."
</item 31>

<item 32>
The Sun (United Kingdom)
Politically, The Sun in the early Murdoch years, remained nominally Labour. It supported the Labour Party led by Harold Wilson in the 1970 General Election,
with the headline "Why It Must Be Labour" but by February 1974 it was calling for a vote for the Conservative Party led by Edward Heath while suggesting that it
might support a Labour Party led by James Callaghan or Roy Jenkins. In the October election an editorial asserted: "ALL our instincts are left rather than right
and we would vote for any able politician who would describe himself as a Social Democrat."
</item 32>

<item 33>
William Shakespeare
William Shakespeare was the son of John Shakespeare, an alderman and a successful glover (glove-maker) originally from Snitterfield, and Mary Arden, the
daughter of an affluent landowning farmer. He was born in Stratford-upon-Avon and baptised there on 26 April 1564. His actual date of birth remains unknown, but
is traditionally observed on 23 April, Saint George's Day. This date, which can be traced to a mistake made by an 18th-century scholar, has proved appealing to
biographers because Shakespeare died on the same date in 1616. He was the third of eight children, and the eldest surviving son.
</item 33>

<item 34>
Staithes group
The group contained renowned artists such as Laura Knight (who kept a studio in the village with her husband and fellow painter Harold Knight), Frederick W.
Jackson, Edward E. Anderson, Joseph R. Bagshawe, Thomas Barrett and James W. Booth.
</item 34>

<item 35>
Rhoda Delaval
Rhoda Delaval was born on 1 July 1725 to Captain Francis Blake Delaval (the elder) and Rhoda Apreece and baptized at St George's, Hanover Square in London on 22
July 1725. She was their oldest daughter of 12 children. Her siblings were Anne Hussey, Mary Elizabeth, Sarah, Robert, George, Henry, Ralph, Francis, Edward,
Thomas, John. Two years after her birth, her brother, Sir Francis Blake Delaval (the younger) (1727–1771) was born. A brother George, who died as a young adult,
also pursued the art of painting with her instructor, Arthur Pond. She was known to be a talented, beautiful woman. One of her sisters was Sarah, Countess of
Mexborough.
</item 35>

<item 36>
Richard Rawle
Richard Rawle was born in 1812 and educated at Trinity College, Cambridge. After graduation, he was ordained in 1839 and accepted the rectory of Cheadle,
Staffordshire. From 1847 to 1864 he was Principal of Codrington College Barbados and then (until his elevation to the Episcopate) Vicar of Tamworth. He died on
10 May 1889.
</item 36>

<item 37>
Chaffey Dam
Chaffey Dam is a minor ungated rock fill with clay core embankment dam with an uncontrolled "morning glory" spillway across the Peel River, located upstream of
the city of Tamworth, in the New England region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply, and water
conservation.
</item 37>

<item 38>
Tammany Hall
Tammany Hall, also known as the Society of St. Tammany, the Sons of St. Tammany, or the Columbian Order, was a New York City political organization founded in
1786 and incorporated on May 12, 1789, as the Tammany Society. It was the Democratic Party political machine that played a major role in controlling New York
City and New York State politics and helping immigrants, most notably the Irish, rise up in American politics from the 1790s to the 1960s. It typically
controlled Democratic Party nominations and political patronage in Manhattan from the mayoral victory of Fernando Wood in 1854 and used its patronage resources
to build a loyal, well - rewarded core of district and precinct leaders; after 1850 the great majority were Irish Catholics.
</item 38>

<item 39>
Alfred, Lord Tennyson
The Right Honourable The Lord Tennyson FRS Alfred Tennyson, 1st Baron Tennyson, by George Frederic Watts (1817 - 1904) 6 August 1809 Somersby, Lincolnshire,
England 6 October 1892 (1892 - 10 - 06) (aged 83) Lurgashall, Sussex, England Resting place Westminster Abbey Occupation Poet Laureate (1850 - 1892) Alma mater
Trinity College, Cambridge (no degree) Literary movement Victorian Spouse Emily Sellwood (m. 1850) Children Hallam Tennyson, 2nd Baron Tennyson Hon. Lionel
Tennyson
</item 39>

<item 40>
Arthur Loftus Tottenham
Arthur Loftus Tottenham (5 April 1838 – 4 December 1887) was a landowner and Conservative politician who sat in the House of Commons from 1880 to 1887.
</item 40>

<item 41>
John Darling and Son
John Darling and Son was an Australian wheat merchant and flour milling company founded in Adelaide, South Australia, for many years the largest in Australia.
It was founded by John Darling Sr. (1831–1905), a businessman of Scottish origin, and Member of Parliament for 25 years. He was succeeded by his eldest son,
John Darling, Jr. (1852–1914), also a Member of Parliament, then by Harold Gordon Darling. It was registered as a private company in Victoria in 1953 with three
directors: Norman Darling, Leonard Darling, and Leonard Gordon Darling.
</item 41>

<item 42>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 42>

<item 43>
John Everett Millais
Sir John Everett Millais, 1st Baronet ( , ; 8 June 1829 – 13 August 1896) was an English painter and illustrator who was one of the founders of the
Pre-Raphaelite Brotherhood. He was a child prodigy who, aged eleven, became the youngest student to enter the Royal Academy Schools. The Pre-Raphaelite
Brotherhood was founded at his family home in London, at 83 Gower Street (now number 7). Millais became the most famous exponent of the style, his painting
"Christ in the House of His Parents" (1850) generating considerable controversy, and painting perhaps the embodiment of the school, "Ophelia", in 1850-51.
</item 43>

<item 44>
James Hemming
James Hemming died in Kingston Hospital, Kingston upon Thames, leaving an estate worth £1,615,879 net. Beneficiaries from his will included Oxfam, National
Children's Bureau, Amnesty International UK, Friends of the Earth, World Wide Fund for Nature, Greenpeace, Cancer Research Campaign, British Humanist
Association, Arthritis and Rheumatism Council, Unicef, and the Adlerian Society for Individual Psychology.
</item 44>

<item 45>
Thatcherism
Thatcherism comprises the conviction, economic, social and political style of the British Conservative Party politician Margaret Thatcher, who was leader of her
party from 1975 to 1990. It has also been used to describe the principles of the British government under Thatcher as Prime Minister from 1979 to 1990 and
beyond into the governments of John Major, Tony Blair and David Cameron. An exponent of Thatcherism is regarded as a "Thatcherite". Thatcherism represented a
systematic, decisive rejection and reversal of the post-war consensus, whereby the major political parties largely agreed on the central themes of Keynesianism,
the welfare state, nationalised industry and close regulation of the British economy. There was one major exception, the NHS, which was widely popular. In 1982,
she promised the British people that the NHS is "safe in our hands".
</item 45>

<item 46>
David Gardiner Tyler
David Gardiner Tyler (July 12, 1846 – September 5, 1927), was a U.S. Democratic Party politician and the ninth child and fourth son of John Tyler, the tenth
President of the United States.
</item 46>

<item 47>
David Belbin
He was born in Sheffield, Yorkshire and has lived in Nottingham since attending the University of Nottingham where he earned a degree in English Literature and
American Studies. After university, he taught English and Media Studies in Nottingham before becoming a full-time writer in 1994. Since 2002, he has worked
part-time at Nottingham Trent University, where he teaches Creative Writing.
</item 47>

<item 48>
Margaret Tudor
Margaret Tudor (28 November 1489 – 18 October 1541) was Queen of Scots from 1503 until 1513 by marriage to James IV of Scotland and then, after her husband died
fighting the English, she became regent for their son James V of Scotland from 1513 until 1515. She was born at Westminster Palace as the eldest daughter of
King Henry VII of England and Elizabeth of York, and granddaughter of Margaret Beaufort, Edward IV of England and Queen Elizabeth Woodville. Margaret Tudor had
several pregnancies, but most of her children died young or were stillborn. As queen dowager she married Archibald Douglas, 6th Earl of Angus. Through her first
and second marriages, respectively, Margaret was the grandmother of both Mary, Queen of Scots, and Mary's second husband, Lord Darnley. Margaret's marriage in
1503 to James IV linked the royal houses of England and Scotland, which a century later resulted in the Union of the Crowns. Upon his ascent to the English
throne, Margaret's great-grandson, James VI and I, was the first person to be monarch of both Scotland and England.
</item 48>

<item 49>
Lord Borthwick
Alexander Nisbet relates that "the first of this ancient and noble family came from Hungary to Scotland, in the retinue of Queen Margaret, in the reign of
Malcolm Canmore, "anno Domini" 1057. A Thomas de Borthwick is mentioned in a charter of Sir Robert Lauder of Quarrelwood, in the reign of King Alexander II."
</item 49>

<item 50>
Jack P. Shepherd
Jack P. Shepherd Jack Peter Shepherd (1988 - 01 - 14) 14 January 1988 (age 30) Occupation Actor Years active 1999 -- present Employer ITV Known for Role of
David Platt Notable work David Platt in Coronation Street Height 5 ft 6 in (1.68 m) Television Coronation Street (2000 --) Children
</item 50>
=== END ITEM id=548ac541e284c43f ===

=== ITEM id=b93e22e439f9b130 ===
Gold sentences and facts:
Sentence 0: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 0.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 0.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 0.2: From the mid-18th century, the Al Saud were imbued with the religious zeal of the Wahhabi Islamic movement.
  Fact 0.3: From the mid-18th century, the Al Saud became aggressively expansionist.
  Fact 0.4: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 0.5: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 0.6: The wars of conquest resulted in Abdulaziz establishing the Kingdom of Saudi Arabia in 1930.
Sentence 1: The association was founded in spring 1983 by Yehuda Meir Indor and Cantors. Aharon Davidi, an Israeli general, was invited to be the first director of the organisation. Most of the volunteers arrived in Israel as part of the organization from the United States and from France. Volunteers are employed in a few weeks the IDF workshops – usually related jobs in maintenance and Logistics. Most volunteers from the US come in groups organized by a US-based non-profit organization Volunteers for Israel. However, Sar-El had 881 volunteers from the United States in 2015.
  Fact 1.0: The association was founded in spring 1983.
  Fact 1.1: The association was founded by Yehuda Meir Indor and Cantors.
  Fact 1.2: Aharon Davidi, an Israeli general, was invited to be the first director of the organisation.
  Fact 1.3: Most of the volunteers arrived in Israel as part of the organization from the United States and from France.
  Fact 1.4: Volunteers are employed for a few weeks in the IDF workshops.
  Fact 1.5: The volunteer jobs in the IDF workshops are usually related to maintenance and logistics.
  Fact 1.6: Most volunteers from the US come in groups organized by a US-based non-profit organization, Volunteers for Israel.
  Fact 1.7: Sar-El had 881 volunteers from the United States in 2015.
Sentence 2: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 2.0: Israel, officially the State of Israel, is a sovereign state in Western Asia.
  Fact 2.1: Israel's name is pronounced /ˈɪzreɪəl/ or /ˈɪzriːəl/.
  Fact 2.2: Israel's Hebrew name is יִשְׂרָאֵל, transliterated Yisrā'el.
  Fact 2.3: Israel's Arabic name is إِسْرَائِيل, transliterated Isrāʼīl.
  Fact 2.4: Israel's official Hebrew name is מְדִינַת יִשְׂרָאֵל, transliterated Medīnat Yisrā'el.
  Fact 2.5: Israel's official Arabic name is دولة إِسْرَائِيل, transliterated Dawlat Isrāʼīl.
  Fact 2.6: Israel is situated in the Middle East.
  Fact 2.7: Israel is at the southeastern shore of the Mediterranean Sea.
  Fact 2.8: Israel is at the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 2.9: Israel shares land borders with Lebanon to the north.
  Fact 2.10: Israel shares a land border with Syria in the northeast.
  Fact 2.11: Israel shares a land border with Jordan on the east.
  Fact 2.12: Israel shares land borders with the Palestinian territories to the east and west, respectively.
  Fact 2.13: The Palestinian territories comprise the West Bank and Gaza Strip.
  Fact 2.14: The Palestinian territories are claimed by the State of Palestine.
  Fact 2.15: The Palestinian territories are partially controlled by Israel.
  Fact 2.16: Israel shares a land border with Egypt to the southwest.
  Fact 2.17: Israel contains geographically diverse features within its relatively small area.
  Fact 2.18: Israel's financial and technology center is Tel Aviv.
  Fact 2.19: Jerusalem is Israel's self-designated capital.
  Fact 2.20: Jerusalem is the most populous individual city under Israel's governmental administration.
  Fact 2.21: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 3.4: The Kingdom of Saudi Arabia has extensive coastlines on the Persian Gulf and the Red Sea.
  Fact 3.5: The Kingdom of Saudi Arabia's coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and the Suez Canal.
  Fact 3.6: The Kingdom of Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 3.7: Most of the Kingdom of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.8: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.9: Because the boundaries are undefined, the exact size of the Kingdom of Saudi Arabia remains unknown.
  Fact 3.10: The Saudi government estimates the country's size at 2,217,949 square kilometres.
  Fact 3.11: Other reputable estimates place the country's size between 2,149,690 and 2,240,000 square kilometres.
  Fact 3.12: Less than 1% of the total area of the Kingdom of Saudi Arabia is suitable for cultivation.
  Fact 3.13: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.

Retrieved items:
<item 1>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 1>

<item 2>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 2>

<item 3>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 3>

<item 4>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 4>

<item 5>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 5>

<item 6>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 6>

<item 7>
Geography of Saudi Arabia
The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen.
Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The
kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly
two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size
of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and
2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the
towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
</item 7>

<item 8>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 8>

<item 9>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 9>

<item 10>
Geology
Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim
conquests had come to an end. Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists, whose works included the earliest writings on
the geology of India, hypothesizing that the Indian subcontinent was once a sea. Drawing from Greek and Indian scientific literature that were not destroyed by
the Muslim conquests, the Persian scholar Ibn Sina (Avicenna, 981–1037) proposed detailed explanations for the formation of mountains, the origin of
earthquakes, and other topics central to modern geology, which provided an essential foundation for the later development of the science. In China, the polymath
Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation: based on his observation of fossil animal shells in a geological stratum in a
mountain hundreds of miles from the ocean, he inferred that the land was formed by erosion of the mountains and by deposition of silt.
</item 10>
=== END ITEM id=b93e22e439f9b130 ===
