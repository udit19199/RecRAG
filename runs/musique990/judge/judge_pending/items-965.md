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

=== ITEM id=1fa1c806f5c42b57 ===
Gold sentences and facts:
Sentence 0: Helen Pitts Douglass (1838–1903) was an American suffragist and abolitionist, known for being the second wife of Frederick Douglass. She also created the Frederick Douglass Memorial and Historical Association.
  Fact 0.0: Helen Pitts Douglass lived from 1838 to 1903.
  Fact 0.1: Helen Pitts Douglass was an American suffragist.
  Fact 0.2: Helen Pitts Douglass was an abolitionist.
  Fact 0.3: Helen Pitts Douglass was the second wife of Frederick Douglass.
  Fact 0.4: Helen Pitts Douglass created the Frederick Douglass Memorial and Historical Association.
Sentence 1: The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass. The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all, and we are all Brethren. ''
  Fact 1.0: The North Star was a nineteenth-century anti-slavery newspaper.
  Fact 1.1: The North Star was published from the Talman Building in Rochester, New York.
  Fact 1.2: The North Star was published by abolitionist Frederick Douglass.
  Fact 1.3: The North Star commenced publication on December 3, 1847.
  Fact 1.4: The North Star ceased as The North Star in June 1851.
  Fact 1.5: The North Star merged with Gerrit Smith's Liberty Party Paper in June 1851 when it ceased.
  Fact 1.6: Gerrit Smith's Liberty Party Paper was based in Syracuse, New York.
  Fact 1.7: The merger formed Frederick Douglass' Paper.
  Fact 1.8: The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all, and we are all Brethren. ''

Retrieved items:
<item 1>
Chrétien DuBois
Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr.,
painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film
director George Lucas. W. E. B. Du Bois is also said to be a descendant.
</item 1>

<item 2>
Everywoman's Husband
Everywoman's Husband is a 1918 American silent drama film directed by Gilbert P. Hamilton and starring Gloria Swanson. A print of the film is preserved at the
UCLA Film and Television Archive.
</item 2>

<item 3>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 3>

<item 4>
Helen Pitts Douglass
Helen Pitts Douglass (1838–1903) was an American suffragist and abolitionist, known for being the second wife of Frederick Douglass. She also created the
Frederick Douglass Memorial and Historical Association.
</item 4>

<item 5>
Frieda Robscheit-Robbins
Frieda S. Robscheit-Robbins (8 June 1888 – 18 December 1973) was a German-born American pathologist who worked closely with George Hoyt Whipple, conducting
research into the use of liver tissue in treatment of pernicious anaemia, co-authoring 21 papers between 1925 and 1930. Whipple received a Nobel Prize in 1934
in recognition of this work, but Robscheit-Robbins was not recognized in this award, although Whipple did share the prize money with her. Had she won the Nobel
Prize alongside Whipple, Robscheit-Robbins would have been the second woman after Marie Curie to win the prestigious international award, and the first American
woman to do so.
</item 5>

<item 6>
African-American candidates for President of the United States
In 1888 Frederick Douglass was invited to speak at the Republican National Convention. Afterward during the roll call vote, he received one vote, so was
nominally a candidate for the presidency. In those years, the candidates for the presidency and vice presidency were chosen by state representatives voting at
the nominating convention. Many decisions were made by negotiations of state and party leaders ``behind closed doors. ''Douglass was not a serious candidate in
contemporary terms.
</item 6>

<item 7>
Ann Arbor, Michigan
The Ann Arbor News, owned by the Michigan-based Booth Newspapers chain, is the major daily newspaper serving Ann Arbor and the rest of Washtenaw County. The
newspaper ended its 174-year print run in 2009, due to economic difficulties. It was replaced by AnnArbor.com, but returned to a limited print publication under
its former name in 2013. Another Ann Arbor-based publication that has ceased production was the Ann Arbor Paper, a free monthly. Ann Arbor has been said to be
the first significant city to lose its only daily paper. The Ann Arbor Chronicle, an online newspaper, covered local news, including meetings of the library
board, county commission, and DDA until September 3, 2014.
</item 7>

<item 8>
William H. Boyce
William Henry Boyce, (November 28, 1855 – February 6, 1942) was an American lawyer and politician from Georgetown, in Sussex County, Delaware, and later from
Dover, in Kent County, Delaware. He was a member of the Democratic Party, who served as Associate Justice of the Delaware Superior Court and U. S.
Representative from Delaware.
</item 8>

<item 9>
Melville J. Herskovits
Melville Jean Herskovits (September 10, 1895 – February 25, 1963) was an American anthropologist who helped establish African and African-American studies in
American academia. He is known for exploring the cultural continuity from African cultures as expressed in African-American communities. He worked with his wife
Frances (Shapiro) Herskovits, also an anthropologist, in the field in South America, the Caribbean and Africa. They jointly wrote several books and monographs
together.
</item 9>

<item 10>
African Meeting House
The façade of the African Meeting House is an adaptation of a design for a townhouse published by Boston architect Asher Benjamin. In addition to its religious
and educational activities, the meeting house became a place for celebrations and political and anti-slavery meetings. The African Meeting House was remodeled
by the congregation in the 1850s.
</item 10>

<item 11>
National League for Opposing Woman Suffrage
The National League for Opposing Woman Suffrage was founded in London in December 1910 to oppose the extension of the voting franchise to women in the United
Kingdom. It was formed as an amalgamation of the Women's National Anti-Suffrage League and the Men's League for Opposing Woman Suffrage. Its first president was
Lord Cromer, and its executive committee consisted of seven men and seven women. In March 1912 Cromer was replaced by Lord Curzon and Lord Weardale as joint
presidents. It continued the publication of the "Anti-Suffrage Review" produced originally by the Women's National Anti-Suffrage League. In 1912 the first Welsh
branch opened in Bangor, following an upsurge in militant action in the country.
</item 11>

<item 12>
Matilde Zimmermann
Matilde Zimmermann (born September 6, 1943) is an American author and professor who ran as the Socialist Workers Party candidate for United States Vice
President in 1980. The party had three different Presidential candidates that year, Andrew Pulley, Richard H. Congress and Clifton DeBerry depending on the
state. She was at the time a writer for the party newspaper "The Militant". Zimmermann also ran as an alternate vice presidential candidate for Andrea Gonzales
in some states in 1984; Melvin T. Mason was the presidential candidate.
</item 12>

<item 13>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 13>

<item 14>
A Jury of Her Peers
"A Jury of Her Peers", written in 1917, is a short story by Susan Glaspell, loosely based on the 1900 murder of John Hossack (not the famed abolitionist), which
Glaspell covered while working as a journalist for the Des Moines Daily News. It is seen as an example of early feminist literature because two female
characters are able to solve a mystery that the male characters cannot. They are aided by their knowledge of women's psychology.
</item 14>

<item 15>
Texar's Revenge, or, North Against South
Texar's Revenge, or, North Against South () is the full title of the English translation of the novel written by the French science-fiction author Jules Verne,
and centers on the story of James Burbank, an antislavery northerner living near Jacksonville, Florida, and Texar, a pro-slavery southerner who holds a vendetta
against Burbank. Originally published in France in 1887, the book received a tepid reaction upon its release in the United States, partly because of Verne's
inexpertise regarding some details of the American Civil War, and has since fallen into obscurity compared to many of Verne's other works.
</item 15>

<item 16>
Lucy Diggs Slowe
In 1922, Slowe was appointed the first Dean of Women at Howard University. She continued in that role at Howard for 15 years until her death. In addition, Slowe
created and led two professional associations to support college administrators.
</item 16>

<item 17>
Margaret Blair Young
Margaret Blair Young (born 1955) is an American author, filmmaker, and writing instructor who taught for thirty years at Brigham Young University.
</item 17>

<item 18>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 18>

<item 19>
Sarah Stewart (author)
Sarah Stewart (born 1939) is an American author of children's books. She is married to David Small and lives in a manor house in Mendon, Michigan.
</item 19>

<item 20>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 20>

<item 21>
Florence Meyer
She was born in New York City, the eldest daughter of Eugene Meyer (1875–1959), future publisher of the Washington Post, and Agnes Elizabeth (Ernst) Meyer
(1887–1970). Her younger sister was the future Washington Post publisher Katharine Graham. Her father was Jewish and her mother was Lutheran, from a family of
German descent. Along with her four siblings, she was baptized as a Lutheran but attended an Episcopal church.
</item 21>

<item 22>
Frédéric Chopin
In 1836, at a party hosted by Marie d'Agoult, Chopin met the French author George Sand (born [Amantine] Aurore [Lucile] Dupin). Short (under five feet, or 152
cm), dark, big-eyed and a cigar smoker, she initially repelled Chopin, who remarked, "What an unattractive person la Sand is. Is she really a woman?" However,
by early 1837 Maria Wodzińska's mother had made it clear to Chopin in correspondence that a marriage with her daughter was unlikely to proceed. It is thought
that she was influenced by his poor health and possibly also by rumours about his associations with women such as d'Agoult and Sand. Chopin finally placed the
letters from Maria and her mother in a package on which he wrote, in Polish, "My tragedy".
</item 22>

<item 23>
John Peter Altgeld
John Peter Altgeld (December 30, 1847 – March 12, 1902) was an American politician and the 20th Governor of Illinois, serving from 1893 until 1897. He was the
first Democrat to govern that state since the 1850s. A leading figure of the Progressive movement, Altgeld signed workplace safety and child labor laws,
pardoned three of the men convicted in the Haymarket Affair, and rejected calls in 1894 to break up the Pullman strike by force. In 1896 he was a leader of the
progressive wing of the Democratic Party, opposing President Grover Cleveland and the conservative Bourbon Democrats. He was defeated for reelection in 1896 in
an intensely fought, bitter campaign.
</item 23>

<item 24>
Wife of Manoah
The wife of Manoah is an unnamed figure the Book of Judges. She is introduced in Judges 13:2 as barren woman. The angel of the Lord appears to her and tells her
she will have a son. She later gives birth to Samson.
</item 24>

<item 25>
Sarah Burney
Sarah Harriet Burney (29 August 1772 – 8 February 1844) was an English novelist, the daughter of musicologist and composer Charles Burney, and half-sister of
the novelist and diarist Frances Burney (Madame d'Arblay). She had some intermittent success with her novels.
</item 25>

<item 26>
Edward Burleson
Edward Burleson (December 15, 1798 – December 26, 1851) was the third Vice President of the Republic of Texas. After Texas was annexed to the United States, he
served in the State Senate. Prior to his government service in Texas, he was a commander of Texian Army forces during the Texas Revolution. Before moving to
Texas, he served in militias in Alabama, Missouri, and Tennessee, and fought in the War of 1812. Burleson was the soldier that was given Santa Anna's sword when
he surrendered.
</item 26>

<item 27>
John Paxton
John Paxton (May 21, 1911, Kansas City, Missouri - January 5, 1985, Santa Monica, California) was an American screenwriter. He was married to Sarah Jane, who
worked in public relations for 20th Century Fox.
</item 27>

<item 28>
Thomas Tudor Tucker
Thomas Tudor Tucker (June 25, 1745 – May 2, 1828) was a Bermuda-born American physician and politician representing Charleston, South Carolina. He was elected
from South Carolina in both the Continental Congress and the U.S. House. He later was appointed as Treasurer of the United States and served from 1801 to his
death in 1828, establishing a record as the longest-serving Treasurer.
</item 28>

<item 29>
Sunday Mercury (New York)
The Sunday Mercury (1839–1896) (sometimes referred to as the New York Sunday Mercury) was a weekly Sunday newspaper published in New York City that grew to
become the highest-circulation weekly newspaper (at least by its own claims) in the United States at its peak. It was known for publishing and popularizing the
work of many notable 19th-century writers, including Charles Farrar Browne and Robert Henry Newell, and was the first Eastern paper to publish Mark Twain. It
was also the first newspaper to provide regular coverage of baseball, and was popular for the extensive war correspondence from soldiers it published during the
Civil War.
</item 29>

<item 30>
Ebenezer Child
Child was an American composer and compiler of sacred music in the early nineteenth century. He was also a farmer and town official in Vermont.
</item 30>

<item 31>
The North Star (anti-slavery newspaper)
The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass.
The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in
Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all,
and we are all Brethren. ''
</item 31>

<item 32>
Robert P. Letcher
Robert Perkins Letcher (February 10, 1788 – January 24, 1861) was a politician and lawyer from the US state of Kentucky. He served as a U.S. Representative,
Minister to Mexico, and the 15th Governor of Kentucky. He also served in the Kentucky General Assembly where he was Speaker of the House in 1837 and 1838. A
strong supporter of the Whig Party, he was a friend of Henry Clay and John J. Crittenden.
</item 32>

<item 33>
Abraham Davenport
Abraham Davenport (1715 – November 20, 1789) was an American politician who served in the Connecticut Governor's Council during the American Revolution, and as
a colonel in the Connecticut state militia. He is famous for his response to his colleagues during New England's Dark Day, which many feared was a sign that the
Last Judgment was approaching. His response was: "I am against adjournment. The day of judgment is either approaching, or it is not. If it is not, there is no
cause for an adjournment; if it is, I choose to be found doing my duty. I wish therefore that candles may be brought."
</item 33>

<item 34>
Republican Party (United States)
Founded in the Northern states in 1854 by anti-slavery activists, modernizers, ex Whigs and ex Free Soilers, the Republican Party quickly became the principal
opposition to the dominant Democratic Party and the briefly popular Know Nothing Party. The main cause was opposition to the Kansas -- Nebraska Act, which
repealed the Missouri Compromise by which slavery was kept out of Kansas. The Northern Republicans saw the expansion of slavery as a great evil. The first
public meeting of the general ``anti-Nebraska ''movement where the name`` Republican'' was suggested for a new anti-slavery party was held on March 20, 1854, in
a schoolhouse in Ripon, Wisconsin. The name was partly chosen to pay homage to Thomas Jefferson's Republican Party.
</item 34>

<item 35>
Scarlett O'Hara
Rhett Butler, a wealthy older bachelor and a society pariah, overhears Scarlett express her love to Ashley during a barbecue at Twelve Oaks, the Wilkes' estate.
Rhett admires Scarlett's willfulness and her departure from accepted propriety as well as her beauty. He pursues Scarlett, but is aware of her impetuousness,
childish spite, and her fixation on Ashley. He assists Scarlett in defiance of proper Victorian mourning customs when her husband, Charles Hamilton, dies in a
training camp, and Rhett encourages her hoydenish behavior (by antebellum custom) in Atlanta society. Scarlett, privately chafing from the strict rules of
polite society, finds friendship with Rhett liberating.
</item 35>

<item 36>
William Cooper Nell
William Cooper Nell (December 16, 1816 – May 25, 1874) was an African-American abolitionist, journalist, publisher, author, and civil servant of Boston,
Massachusetts, who worked for integration of schools and public facilities in the state. Writing for abolitionist newspapers "The Liberator" and "The North
Star", he helped publicize the anti-slavery cause. He published the "North Star" from 1847 to 18xx, moving temporarily to Rochester, New York.
</item 36>

<item 37>
National Woman's Party
The National Woman's Party, like the Congressional Union, was under the leadership of Alice Paul, who learned from militant suffragettes in Britain who used a
variety of tactics to gain publicity for the cause of suffrage. Paul's strategy was to use publicity to hold the party in power, the Democratic Party and
President Woodrow Wilson, responsible for the status of woman suffrage. Starting in January 1917, NWP members known as Silent Sentinels continued their quest
for equality by protesting outside the White House.
</item 37>

<item 38>
Lincoln's House Divided Speech
The House Divided Speech was an address given by Abraham Lincoln, later President of the United States, on June 16, 1858 at what was then the Illinois State
Capitol in Springfield, after he had accepted the Illinois Republican Party's nomination as that state's US senator. The speech became the launching point for
his unsuccessful campaign for the seat, held by Stephen A. Douglas; the campaign would climax with the Lincoln - Douglas debates of 1858.
</item 38>

<item 39>
The Other House
The Other House is a novel by Henry James, first published as a serial in the "Illustrated London News" in 1896 and then as a book later the same year. Set in
England, this book is something of an oddity in the James canon for its plot revolving around a murder. The novel was originally planned as a play called "The
Promise". James sketched a scenario for the play in 1893, but it didn't interest theater managers. In 1896 James converted the scenario into "The Other House"
for publication in a popular weekly magazine. He converted the novel back into a play in 1909, but it again failed to be produced.
</item 39>

<item 40>
Annie Esmond
Esmond was born in Surrey, England. She made her stage debut in pantomime in Sheffield in 1891 and later appeared on the American as well as British stage for
many years before going into silent films and later talkies. She became a prolific supporting actress in films, often playing servants and nannies, as in "Dear
Octopus" (1943).
</item 40>

<item 41>
Sarah Osborne
All three women were considered social outcasts, albeit for different reasons. Tituba was an enslaved woman for Samuel Parris and his family; she and Sarah Good
were both poor women, whereas Osborne was not. Osborne had not attended church in almost three years due to a long illness, and was still dealing with legal
issues with the Putnam family. The accusations against Osborne likely were the product of powerful suggestions from the Putnam family. The warrant for Sarah
Osborne's arrest was written for March 1, 1692. She was to be placed in the Boston jails for the duration of her examinations and trials and was sent to Boston
along with Tituba and Sarah Good on March 7th, 1692. During her examinations, she claimed she was innocent and denied being involved with evil spirits or
hurting the children. She did not confess, nor did she accuse anyone else. This contrasts Tituba's account, who confessed to witchcraft and claimed that Osborne
and Sarah Good participated in witchcraft with her. Osborne died in jail on May 10, 1692, believed to have been 49 years of age.
</item 41>

<item 42>
Ona Munson
Ona Munson (born Owena Wolcott; June 16, 1903 -- February 11, 1955) was an American actress perhaps best known for her portrayal of madam Belle Watling in Gone
with the Wind (1939).
</item 42>

<item 43>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 43>

<item 44>
Katharine Smith Salisbury
Katharine Smith Salisbury (July 8, 1813 – February 1, 1900) was a sister to Joseph Smith and an early convert in the Latter Day Saint movement.
</item 44>

<item 45>
Margaret Mayo (playwright)
Margaret Mayo, born Lillian Elizabeth Slatten (November 19, 1882 in Brownsville, Illinois – February 25, 1951), was an American actress, playwright and
screenwriter.
</item 45>

<item 46>
Alexis Caswell Angell
Angell was the son of James Burrill Angell and Sarah Swope Caswell, and was named for his maternal grandfather, Alexis Caswell, later President of Brown
University. Angell was 14 when his family moved to Ann Arbor, Michigan when his father was appointed President of the University of Michigan. In 1880, he
married Fanny Cary Cooley, daughter of Law Professor Thomas McIntyre Cooley.
</item 46>

<item 47>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 47>

<item 48>
Jessie Woodrow Wilson Sayre
Jessie Woodrow Wilson Sayre (August 28, 1887 – January 15, 1933) was a daughter of US President Woodrow Wilson and Ellen Louise Axson. She was a political
activist, and "She worked vigorously for women's suffrage, social issues, and to promote her father's call for a League of Nations, and emerged as a force in
the Massachusetts Democratic Party."
</item 48>

<item 49>
Susan Paul
Susan Paul (1809–1841) was an African-American abolitionist from Boston, Massachusetts. A primary school teacher and member of the Boston Female Anti-Slavery
Society, Paul also wrote the first biography of an African American published in the United States. The book, "Memoir of James Jackson", was published in 1835.
</item 49>

<item 50>
Lilian Turner
Lilian Turner (21 August 1867 – 25 August 1956), born Lilian Wattnall Burwell, was the elder sister of Ethel Turner and the daughter of Bennett George and Sarah
Jane Burwell. Bennett George Burwell died when Lilian was still a young child, and her mother married a widower, Henry Turner, a year later. Both Lilian and
Ethel would later take their step-father's name for their professional writing careers. Sarah and Henry had a daughter, Jeannie Rose (born 1873), but Henry died
suddenly in 1878. The following year, Sarah took her three daughters to Australia, where she met and married Charles Cope in Sydney.
</item 50>

<item 51>
Age of Enlightenment
Francesco Algarotti, writing for a growing female audience, published Il Newtonianism per le dame, which was a tremendously popular work and was translated from
Italian into English by Elizabeth Carter. A similar introduction to Newtonianism for women was produced by Henry Pembarton. His A View of Sir Isaac Newton's
Philosophy was published by subscription. Extant records of subscribers show that women from a wide range of social standings purchased the book, indicating the
growing number of scientifically inclined female readers among the middling class. During the Enlightenment, women also began producing popular scientific works
themselves. Sarah Trimmer wrote a successful natural history textbook for children titled The Easy Introduction to the Knowledge of Nature (1782), which was
published for many years after in eleven editions.
</item 51>

<item 52>
Martha Smith
Martha Anne Smith (born October 16, 1952) is an American actress, model and real estate broker. Smith attended Michigan State University, where she acquired
fluency in French and Italian.
</item 52>

<item 53>
Samuel Carey Bradshaw
Samuel Carey Bradshaw (June 10, 1809 – June 9, 1872) was an Opposition Party member of the U.S. House of Representatives from Pennsylvania.
</item 53>

<item 54>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 54>

<item 55>
Act Prohibiting Importation of Slaves
The Act Prohibiting Importation of Slaves of 1807 (2 Stat. 426, enacted March 2, 1807) is a United States federal law that stated that no new slaves were
permitted to be imported into the United States. It took effect in 1808, the earliest date permitted by the United States Constitution.
</item 55>

<item 56>
Hod Lisenbee
Lisenbee was born on September 23, 1898, in Clarksville, Tennessee, to John M. Lisenbee and Sarah Adiline Lisenbee, both of Clarksville, the second of six
children. He attended Southwestern Presbyterian University, now Austin Peay State University in Clarksville, Tennessee, and he was married to Ms. Carrie West, a
nurse graduate student. Together they had two daughters.
</item 56>

<item 57>
Ashley Wilkes
Ashley is the man with whom Scarlett O'Hara is obsessed. Gentlemanly yet indecisive, he loves Scarlett, but finds he has more in common with Melanie, his
distant cousin and later his wife. However, he is tormented by his attraction to Scarlett. Unfortunately for him and Scarlett, his failure to deal with his true
feelings for her ruins any chance she has for real happiness with Rhett Butler. Ashley is a complicated character. He is not sympathetic to the cause of the
North. However, he is n't an ardent Confederate patriot, either. What Ashley loves about the South is the serene, peaceful life that he and his dear ones know
at Twelve Oaks and similar plantations. At one point (following the war) he comments to Scarlett that ``had the war not come he would have spent his life
happily buried at Twelve Oaks. ''
</item 57>

<item 58>
E. E. Aiken
Born in Newington, Connecticut, he graduated from Yale University in 1881, where he was Phi Beta Kappa and a member of Skull and Bones. The following year he
published "The Secret Society System." While not naming Skull and Bones, he objected to the exclusiveness of societies and fraternities. He wrote: "Real
friendship is not the result of formal compacts and societies; the spiritual bond is the true one, covenants of friendship are unnecessary, compacts are made
for different ends."
</item 58>

<item 59>
Linda Greenhouse
Linda Joyce Greenhouse (born January 9, 1947) is the Knight Distinguished Journalist in Residence and Joseph M. Goldstein Lecturer in Law at Yale Law School.
She is a Pulitzer Prize-winning reporter who covered the United States Supreme Court for nearly three decades for "The New York Times". She is President of the
American Philosophical Society (since 2017), and a member of the Phi Beta Kappa Senate.
</item 59>

<item 60>
Mary Birdsall
Mary B. Thistlethwaite Birdsall (1828–1894) was born in Pennsylvania to English immigrants. She grew up on a farm near Richmond, Indiana, where she married
Thomas Birdsall in 1848. They had three sons together. She was a journalist, a suffragist, and a temperance worker. She began her journalism career as the
woman's editor at the "Indiana Farmer" newspaper. For about five years she owned "The Lily", a newspaper for women, which she purchased from suffragist Amelia
Bloomer in 1854. She helped organize the second women's rights convention in Indiana. At that Indiana Convention in 1852, she was elected to be secretary for
the newly formed Indiana Woman's Suffrage Association (IWSA), eventually becoming president of the organization. Birdsall was a vice-president at the fourth
National Women's Rights Convention in Cleveland, Ohio, in 1853. She was among the first three women to address the Indiana legislature to present the 1859
Women's Rights Petition, speaking for a half-hour in support of women's suffrage.
</item 60>

<item 61>
William Bross Lloyd
William Bross Lloyd (February 24, 1875 – June 30, 1946) was an American attorney and political activist. The oldest son of the muckraking journalist Henry
Demarest Lloyd and Jessie Bross, daughter of "Chicago Tribune" founder William Bross, William Bross Lloyd is best remembered as a founding member and financial
angel of the fledgling Communist Labor Party of America, forerunner of the Communist Party USA.
</item 61>

<item 62>
Eugene V. Debs
Eugene Victor Debs (November 5, 1855 – October 20, 1926) was an American socialist, political activist, trade unionist, one of the founding members of the
Industrial Workers of the World (IWW) and five times the candidate of the Socialist Party of America for President of the United States. Through his
presidential candidacies as well as his work with labor movements, Debs eventually became one of the best-known socialists living in the United States.
</item 62>

<item 63>
Jesse Bennett
Dr. Jesse Bennett (July 10, 1769 -- July 13, 1842) was the first American physician to perform a successful Caesarean section, which he performed on his own
wife at the birth of their only child on January 14, 1794.
</item 63>

<item 64>
Ralph de Toledano
Ralph de Toledano (1916–2007) was a 20th-century American writer in the conservative movement in the United States throughout the second half of the 20th
century. A friend of Richard Nixon, he was a journalist and editor of "Newsweek" and the "National Review", and the author of 26 books, including two novels and
a book of poetry. Besides his political contributions, he also wrote about music, particularly jazz.
</item 64>

<item 65>
John Doby Kennedy
John Doby Kennedy (January 5, 1840 – April 14, 1896) was a general in the Confederate States Army during the American Civil War, as well as a post-war planter,
attorney, politician, and the 57th Lieutenant Governor of South Carolina serving under Governor Johnson Hagood.
</item 65>

<item 66>
Clement Claiborne Clay
Clement Claiborne Clay (December 13, 1816 – January 3, 1882), also known as C. C. Clay, Jr., was a United States Senator (Democrat) from the state of Alabama
from 1853 to 1861, and a Confederate States Senator from Alabama from 1862 to 1864. His portrait appeared on the Confederate one-dollar note (4th issue and
later).
</item 66>

<item 67>
Mary Anning
After her death in 1847, her unusual life story attracted increasing interest. An uncredited author in All the Year Round, edited by Charles Dickens, wrote of
her in 1865 that ``(t) he carpenter's daughter has won a name for herself, and has deserved to win it. ''It has often been claimed that her story was the
inspiration for the 1908 tongue - twister`` She sells seashells on the seashore'' by Terry Sullivan. In 2010, one hundred and sixty - three years after her
death, the Royal Society included Anning in a list of the ten British women who have most influenced the history of science.
</item 67>

<item 68>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 68>

<item 69>
Paulsdale
Paulsdale, in Mount Laurel Township, New Jersey, was the birthplace and childhood home of Alice Paul, a major leader in the Women's suffrage movement in the
United States. Paulsdale was designated a National Historic Landmark in 1991.
</item 69>

<item 70>
Ellen Hamlin
Ellen Vesta Emery Hamlin (September 14, 1835 – February 1, 1925) was the second wife of Vice President Hannibal Hamlin who served in the first term of the
administration of President Abraham Lincoln. They were married a year after the death of his first wife Sarah Jane Emery in 1855 who was also her half-sister.
She had two children with Hannibal Hamlin: Hannibal Emery, who later became the attorney general of Maine, and Frank. Hamlin also had four children from his
first marriage: George Hamlin, Charles Hamlin, Cyrus Hamlin, and Sarah Hamlin Batchelder.
</item 70>

<item 71>
Mary E. Switzer
Mary Elizabeth Switzer (February 16, 1900 - October 16, 1971) was an American public administrator and social reformer. She is best remembered for her work on
the 1954 Vocational Rehabilitation Act, which provided a great expansion of vocational rehabilitation service for people with disabilities. She publicized the
government's growing role in vocational rehabilitation and encouraged expansion of vocational rehabilitation projects among non-governmental organizations.
</item 71>

<item 72>
Anne-Antoinette Diderot
Anne-Antoinette Diderot (born Anne-Antoinette Champion 22 February 1710 – 10 April 1796) was the wife of the pioneer encyclopedist Denis Diderot and the mother
of his only surviving child, Marie-Angélique Diderot (1753–1824).
</item 72>

<item 73>
Eiluned Lewis
Born in Penstrowed near Newtown, Montgomeryshire, Lewis was educated at Levana School, Wimbledon, and Westfield College, London. She had a long period of work
on the "Sunday Times", where she became assistant editor, and from 1944 until her death in 1979 she also wrote for the magazine "Country Life".
</item 73>

<item 74>
Anna Claypoole Peale
Anna Claypoole Peale was born on March 6, 1791, in Philadelphia, Pennsylvania, to James Peale (1749–1831) and Mary Chambers Claypoole Peale (1753–1829). Anna
was the fourth of six children, and the third daughter. Her siblings were: Jane Ramsay (1785–1834), Maria (1787–1866), James Jr. (1789–1876), Margaretta
Angelica (1795–1882), Sarah Miriam (Sally) (1800–1885) and Eleanor. Anna was the only child to carry the Claypoole name, and used it throughout her career.
</item 74>

<item 75>
Minnie Cumnock Blodgett
Minnie Cumnock Blodgett (1862–1931) graduated from Vassar College in 1884, later becoming a trustee (1917–1931). She is the mother of Katharine Blodgett Hadley
(VC '20), who was also a Vassar trustee (1942–1954), and was chairman of the Board (1945–1952).
</item 75>

<item 76>
Silent Sentinels
The Silent Sentinels were a group of women in favor of women's suffrage organized by Alice Paul and the National Woman's Party. They protested in front of the
White House during Woodrow Wilson's presidency starting on January 10, 1917. The Silent Sentinels started to protest after a meeting with the president on
January 9, 1917, during which he told the women to ``concert public opinion on behalf of women's suffrage. ''The women protested for six days a week until June
4, 1919 when the Nineteenth Amendment to the United States Constitution was passed both by the House of Representatives and the Senate.
</item 76>

<item 77>
Alson Streeter
Alson Jenness Streeter (January 18, 1823 – November 24, 1901) was an American farmer, miner and politician who was the Union Labor Party nominee in the United
States presidential election of 1888. Streeter, alongside his vice presidential running mate Charles E. Cunningham of Arkansas, finished fourth in a field of
six in the election, garnering 149,115 votes or 1.31 percent of the nationwide total.
</item 77>

<item 78>
John C. Petersen
John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State
Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed
by a Democrat).
</item 78>

<item 79>
The First Blast of the Trumpet Against the Monstruous Regiment of Women
The First Blast of the Trumpet Against the Monstruous Regiment of Women is a polemical work by the Scottish reformer John Knox, published in 1558. It attacks
female monarchs, arguing that rule by females is contrary to the Bible.
</item 79>

<item 80>
American Civil War
Eight remaining slave states continued to reject calls for secession. Outgoing Democratic President James Buchanan and the incoming Republicans rejected
secession as illegal. Lincoln's March 4, 1861, inaugural address declared that his administration would not initiate a civil war. Speaking directly to the
``Southern States '', he attempted to calm their fears of any threats to slavery, reaffirming,`` I have no purpose, directly or indirectly to interfere with the
institution of slavery in the United States where it exists. I believe I have no lawful right to do so, and I have no inclination to do so.'' After Confederate
forces seized numerous federal forts within territory claimed by the Confederacy, efforts at compromise failed and both sides prepared for war. The Confederates
assumed that European countries were so dependent on ``King Cotton ''that they would intervene, but none did, and none recognized the new Confederate States of
America.
</item 80>

<item 81>
Enos Bronson
Enos Bronson (March 31, 1774–April 22, 1823) was an American writer and newspaper publisher. A graduate of Yale College, he became the first head of the newly
founded Deerfield Academy.
</item 81>

<item 82>
Slavery Abolition Act 1833
The Slavery Abolition Act 1833 (3 & 4 Will. IV c. 73) was an 1833 Act of the Parliament of the United Kingdom abolishing slavery throughout the British Empire
(with the exceptions ``of the Territories in the Possession of the East India Company '', Ceylon, now Sri Lanka, and Saint Helena; the exceptions were
eliminated in 1843). The Act was repealed in 1998 as part of a wider rationalisation of English statute law, but later anti-slavery legislation remains in
force.
</item 82>

<item 83>
Jane Stafford
Jane Stafford (1899–1991) was an American medical writer and chemist. She wrote a nationally syndicated newspaper column called "Your Health - Here's How" and
worked for Science Service. She wrote about cancer, polio, heart disease, influenza, sexually transmitted disease, and vitamins.
</item 83>

<item 84>
This Misery of Boots
This Misery of Boots is a 1907 political tract by H. G. Wells advocating socialism. Published by the Fabian Society, "This Misery of Boots" is the expansion of
a 1905 essay with the same name. Its five chapters condemn private property in land and means of production and calls for their expropriation by the state "not
for profit, but for service."
</item 84>

<item 85>
Duchess Marie Antoinette of Mecklenburg
Duchess Marie Antoinette of Mecklenburg-Schwerin, also "Manette" (Marie Antoinette Margarethe Mathilde; 28 May 1884 – 26 October 1944) was the second daughter
of Duke Paul Frederick of Mecklenburg and the Austrian-born Princess Marie of Windisch-Graetz.
</item 85>

<item 86>
Margo Burns
Margo Burns is a historian (A.B., Mount Holyoke College, 1980, M.A., University of New Hampshire, 1991) specializing in the Salem witch trials and related
events, especially those in North Andover. She is an Associate Editor and Project Manager of the book "Records of the Salem Witch-Hunt" (Bernard Rosenthal,
Editor, Cambridge University Press, 2009). She resides in New Hampshire.
</item 86>

<item 87>
Mary Chesnut's Civil War
Mary Chesnut's Civil War is an annotated collection of the diaries of Mary Boykin Chesnut, an upper-class planter who lived in South Carolina during the
American Civil War. The diaries were extensively annotated by historian C. Vann Woodward and published by Yale University Press in 1981. For his work on the
book, Woodward was awarded the 1982 Pulitzer Prize for History.
</item 87>

<item 88>
José Ortega Spottorno
José Ortega Spottorno (November 13, 1916 – February 18, 2002) was a Spanish journalist and publisher. Born in Madrid to famous philosopher José Ortega y Gasset
and Rosa Spottorno Topete, José Ortega Spottorno was the founder of affordable paperback publishing firm Alianza Editorial and the Spanish daily newspaper "El
País", which quickly became the bestselling Spanish newspaper, a crown it holds to this day. He was survived by his wife, Simone Ortega, and three children, one
of whom works as a journalist for "El País".
</item 88>

<item 89>
Charles Chauncey Burr
Charles Chauncey Burr (1817–1883) was an American journalist, author, and publisher. A native of Maine, he became an intimate friend of Edgar Allan Poe and his
family, and published a number of magazines and newspapers.
</item 89>

<item 90>
John Blair Smith Todd
John Blair Smith Todd (April 4, 1814 – January 5, 1872) was a Delegate from Dakota Territory to the United States House of Representatives and a general in the
Union Army during the American Civil War.
</item 90>

<item 91>
John Carteret Pilkington
John Carteret Pilkington (1730-1763) was an Irish singer and writer who left lively memoirs of his early life and collaborated on the memoirs of his mother
Laetitia Pilkington.
</item 91>

<item 92>
George Wickham
George Wickham Gender Male Occupation Officer in Colonel Forster's regiment. Income Less than 100 pounds a year. Family Spouse (s) Lydia Bennet Romantic
interest (s) Georgiana Darcy Elizabeth Bennet Mary King
</item 92>

<item 93>
Daniel Dunklin
Daniel Dunklin (January 14, 1790 – August 25, 1844) was the fifth Governor of Missouri, serving from 1832 to 1836. He also served as the state's third
Lieutenant Governor. Dunklin is considered the "Father of Public Schools" in Missouri. Dunklin was also the father-in-law of Missouri Lieutenant Governor
Franklin Cannon. Dunklin County, in the Missouri bootheel, is named so in his honor.
</item 93>

<item 94>
Hazel Miner
After her death, she became a national American heroine. Her actions were celebrated in a folk ballad and were published in many newspaper and magazine articles
in the subsequent decades.
</item 94>

<item 95>
Thomas S. Hinde
Thomas Spottswood Hinde (April 19, 1785 – February 9, 1846) was an American newspaper editor, opponent of slavery, author, historian, real estate investor,
Methodist minister and a founder of the city of Mount Carmel, Illinois. Members of the Hinde family were prominent in Virginia, Kentucky, Ohio, and Illinois.
His sons Charles T. Hinde became a shipping magnate and Edmund C. Hinde an adventurer. He was the father-in-law of judge Charles H. Constable.
</item 95>

<item 96>
Hello
Hello, with that spelling, was used in publications in the US as early as the 18 October 1826 edition of the Norwich Courier of Norwich, Connecticut. Another
early use was an 1833 American book called The Sketches and Eccentricities of Col. David Crockett, of West Tennessee, which was reprinted that same year in The
London Literary Gazette. The word was extensively used in literature by the 1860s.
</item 96>

<item 97>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 97>

<item 98>
New York (state)
Both the Dutch and the British imported African slaves as laborers to the city and colony; New York had the second - highest population of slaves after
Charleston, South Carolina. Slavery was extensive in New York City and some agricultural areas. The state passed a law for the gradual abolition of slavery soon
after the Revolutionary War, but the last slave in New York was not freed until 1827.
</item 98>

<item 99>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 99>

<item 100>
Harriet Arbuthnot
Born into the periphery of the British aristocracy and married to a politician and member of the establishment, she was perfectly placed to meet all the key
figures of the Regency and late Napoleonic eras. Recording meetings and conversations often verbatim, she has today become the "Mrs. Arbuthnot" quoted in many
biographies and histories of the era. Her observations and memories of life within the British establishment are not confined to individuals but document
politics, great events and daily life with an equal attention to detail, providing historians with a clear picture of the events described. Her diaries were
themselves finally published in 1950 as The Journal of Mrs Arbuthnot.
</item 100>
=== END ITEM id=1fa1c806f5c42b57 ===

=== ITEM id=63562cd0facb382b ===
Gold sentences and facts:
Sentence 0: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 0.0: Bang Bon is one of the 50 districts (khet) of Bangkok, Thailand.
  Fact 0.1: Bang Bon's neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok.
  Fact 0.2: Bang Bon's neighbours, clockwise from north, include Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province.
  Fact 0.3: Bang Bon's neighbours, clockwise from north, include Nong Khaem District of Bangkok.
Sentence 1: Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V (Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
  Fact 1.0: Siddhi Savetsila was born in Bangkok.
  Fact 1.1: Siddhi Savetsila comes from an aristocratic background.
  Fact 1.2: Siddhi Savetsila's father was a high-ranking official in the royal government.
  Fact 1.3: Siddhi Savetsila's paternal grandfather was Henry Alabaster.
  Fact 1.4: Henry Alabaster was the British consul in Siam during the reign of King Rama IV (Mongkut).
  Fact 1.5: Henry Alabaster later served as an advisor to King Rama V (Chulalongkorn).
  Fact 1.6: Siddhi Savetsila's mother was an offspring of the influential Bunnag family.
  Fact 1.7: Siddhi Savetsila's mother was the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut).
  Fact 1.8: Siddhi Savetsila is a direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
Sentence 2: The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang (consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions of China).
  Fact 2.0: The Axis states which assisted Japan included the authoritarian government of Thailand in World War II.
  Fact 2.1: The Thai government quickly formed a temporary alliance with the Japanese in 1941.
  Fact 2.2: The Japanese forces were already invading the peninsula of southern Thailand when Thailand formed the alliance.
  Fact 2.3: The Phayap Army sent troops to invade and occupy northeastern Burma.
  Fact 2.4: Northeastern Burma was former Thai territory.
  Fact 2.5: Northeastern Burma had been annexed by Britain much earlier.
  Fact 2.6: The Japanese puppet states of Manchukuo and Mengjiang were also involved.
  Fact 2.7: Manchukuo consisted of most of Manchuria.
  Fact 2.8: Mengjiang consisted of parts of Inner Mongolia.
  Fact 2.9: The collaborationist Wang Jingwei regime was also involved.
  Fact 2.10: The Wang Jingwei regime controlled the coastal regions of China.

Retrieved items:
<item 1>
Pacific War
In September 1940, Japan decided to cut China's only land line to the outside world by seizing Indochina, which was controlled at the time by Vichy France.
Japanese forces broke their agreement with the Vichy administration and fighting broke out, ending in a Japanese victory. On 27 September Japan signed a
military alliance with Germany and Italy, becoming one of the three Axis Powers. In practice, there was little coordination between Japan and Germany until
1944, by which time the U.S. was deciphering their secret diplomatic correspondence.
</item 1>

<item 2>
Siddhi Savetsila
Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal
grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V
(Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a
direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
</item 2>

<item 3>
Molotov–Ribbentrop Pact
In an effort to demonstrate peaceful intentions toward Germany, on 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan. While Stalin had
little faith in Japan's commitment to neutrality, he felt that the pact was important for its political symbolism, to reinforce a public affection for Germany.
Stalin felt that there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union. Stalin did not know that Hitler
had been secretly discussing an invasion of the Soviet Union since summer 1940, and that Hitler had ordered his military in late 1940 to prepare for war in the
east regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.
</item 3>

<item 4>
Samoa
After repeated efforts by the Samoan independence movement, the New Zealand Western Samoa Act 1961 of 24 November 1961 granted Samoa independence effective 1
January 1962, upon which the Trusteeship Agreement terminated. Samoa also signed a friendship treaty with New Zealand. Samoa, the first small-island country in
the Pacific to become independent, joined the Commonwealth of Nations on 28 August 1970. While independence was achieved at the beginning of January, Samoa
annually celebrates 1 June as its independence day.
</item 4>

<item 5>
Modern history
The Maratha states, following the Anglo-Maratha wars, eventually lost to the British East India Company in 1818 with the Third Anglo-Maratha War. The rule
lasted until 1858, when, after the Indian rebellion of 1857 and consequent of the Government of India Act 1858, the British government assumed the task of
directly administering India in the new British Raj. In 1819 Stamford Raffles established Singapore as a key trading post for Britain in their rivalry with the
Dutch. However, their rivalry cooled in 1824 when an Anglo-Dutch treaty demarcated their respective interests in Southeast Asia. From the 1850s onwards, the
pace of colonization shifted to a significantly higher gear.
</item 5>

<item 6>
British Empire
The pro-decolonisation Labour government, elected at the 1945 general election and led by Clement Attlee, moved quickly to tackle the most pressing issue facing
the empire: that of Indian independence. India's two major political parties—the Indian National Congress and the Muslim League—had been campaigning for
independence for decades, but disagreed as to how it should be implemented. Congress favoured a unified secular Indian state, whereas the League, fearing
domination by the Hindu majority, desired a separate Islamic state for Muslim-majority regions. Increasing civil unrest and the mutiny of the Royal Indian Navy
during 1946 led Attlee to promise independence no later than 1948. When the urgency of the situation and risk of civil war became apparent, the newly appointed
(and last) Viceroy, Lord Mountbatten, hastily brought forward the date to 15 August 1947. The borders drawn by the British to broadly partition India into Hindu
and Muslim areas left tens of millions as minorities in the newly independent states of India and Pakistan. Millions of Muslims subsequently crossed from India
to Pakistan and Hindus vice versa, and violence between the two communities cost hundreds of thousands of lives.
</item 6>

<item 7>
Gandhi–Irwin Pact
The Gandhi Irwin Pact was a political agreement signed by Mahatma Gandhi and the then Viceroy of India, Lord Irwin on 5 March 1931 before the second Round Table
Conference in London. Before this, the viceroy Lord Irwin announced in October 1929, a vague offer of 'dominion status' for India in an unspecified future and a
Round Table Conference to discuss a future constitution. The second round table conference which was held in 1931.
</item 7>

<item 8>
Sino-Indonesian Dual Nationality Treaty
The Sino-Indonesian Dual Nationality Treaty was a bilateral agreement between the People's Republic of China and the Republic of Indonesia that forced Chinese
Indonesians with dual nationality of both countries to choose citizenship of just one. It was signed by Zhou Enlai, Premier and Foreign Minister of China, and
Sunario, Foreign Minister of Indonesia, on 22 April 1955 during the Asian–African Conference in Bandung. Following ratification by both parties, the treaty came
into force on 20 January 1960 after an exchange of the instruments of ratification in Beijing.
</item 8>

<item 9>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 9>

<item 10>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 10>

<item 11>
Indian National Army
The Indian National Army (INA; Azad Hind Fauj / ˈɑːzɑːð ˈhinð ˈfɔːdʒ /; lit.: Free Indian Army) was an armed force formed by Indian nationalists in 1942 in
Southeast Asia during World War II. Its aim was to secure Indian independence from British rule. It formed an alliance with Imperial Japan in the latter's
campaign in the Southeast Asian theatre of WWII. The army was first formed in 1942 under Mohan Singh, by Indian PoWs of the British - Indian Army captured by
Japan in the Malayan campaign and at Singapore. This first INA collapsed and was disbanded in December that year after differences between the INA leadership
and the Japanese military over its role in Japan's war in Asia. It was revived under the leadership of Subhas Chandra Bose after his arrival in Southeast Asia
in 1943. The army was declared to be the army of Bose's Arzi Hukumat - e-Azad Hind (the Provisional Government of Free India).
</item 11>

<item 12>
Satyavrata Siddhantalankar
Prof. Satyavrata Siddhantalankar (1898–1992) was an Indian educationist and parliamentarian. He was the Vice-Chancellor of the Gurukul Kangri Vishwavidyalaya
and wrote a number of books on education & social science. He was nominated as a member of Rajya Sabha in 1964 and served till 1968.
</item 12>

<item 13>
Pacific War
It is generally considered that the Pacific War began on 7/8 December 1941, on which date Japan invaded Thailand and attacked the British possessions of Malaya,
Singapore, and Hong Kong as well as the United States military bases in Hawaii, Wake Island, Guam and the Philippines. Some historians contend that the conflict
in Asia can be dated back to 7 July 1937 with the beginning of the Second Sino-Japanese War between the Empire of Japan and the Republic of China, or possibly
19 September 1931, beginning with the Japanese invasion of Manchuria. However, it is more widely accepted that the Pacific War itself started in early December
1941, with the Sino-Japanese War then becoming part of it as a theater of the greater World War II.[nb 9]
</item 13>

<item 14>
Meiji (era)
The Meiji government assured the foreign powers that it would follow the old treaties negotiated by the bakufu and announced that it would act in accordance
with international law. Mutsuhito, who was to reign until 1912, selected a new reign title—Meiji, or Enlightened Rule—to mark the beginning of a new era in
Japanese history. To further dramatize the new order, the capital was relocated from Kyoto, where it had been situated since 794, to Tokyo (Eastern Capital),
the new name for Edo. In a move critical for the consolidation of the new regime, most daimyōs voluntarily surrendered their land and census records to the
Emperor in the abolition of the Han system, symbolizing that the land and people were under the Emperor's jurisdiction.
</item 14>

<item 15>
Jamsetji Tata
Jamsetji Tata joined his father in Mumbai at the age of 14 and enrolled at the Elphinstone College completing his education as a 'Green Scholar' (an equivalent
of a graduate). He was married to Hirabai Daboo while he was still a student. He graduated from college in 1858 and joined his father's trading firm. It was a
turbulent time to start a business as the Indian Rebellion of 1857 had just been suppressed by the British government.
</item 15>

<item 16>
Imperialism
During the First Sino-Japanese War in 1894, Japan absorbed Taiwan. As a result of the Russo-Japanese War in 1905, Japan took part of Sakhalin Island from
Russia. Korea was annexed in 1910. During World War I, Japan took German-leased territories in China’s Shandong Province, as well as the Mariana, Caroline, and
Marshall Islands. In 1918, Japan occupied parts of far eastern Russia and parts of eastern Siberia as a participant in the Siberian Intervention. In 1931 Japan
conquered Manchuria from China. During the Second Sino-Japanese War in 1937, Japan's military invaded central China and by the end of the Pacific War, Japan had
conquered much of the Far East, including Hong Kong, Vietnam, Cambodia, Myanmar, the Philippines, Indonesia, part of New Guinea and some islands of the Pacific
Ocean. Japan also invaded Thailand, pressuring the country into a Thai/Japanese alliance. Its colonial ambitions were ended by the victory of the United States
in the Second World War and the following treaties which remanded those territories to American administration or their original owners.
</item 16>

<item 17>
Subsidiary alliance
It was framed by Lord Wellesley, British Governor - General in India from 1798 to 1805. Early in his governorship, Wellesley adopted a policy of
non-intervention in the princely states, but he later adopted the policy of forming subsidiary alliances, which played a major role in the expansion of British
rule in India.
</item 17>

<item 18>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 18>

<item 19>
Samurai
Following the Battle of Hakusukinoe against Tang China and Silla in 663 AD that led to a Japanese retreat from Korean affairs, Japan underwent widespread
reform. One of the most important was that of the Taika Reform, issued by Prince Naka no Ōe (Emperor Tenji) in 646 AD. This edict allowed the Japanese
aristocracy to adopt the Tang dynasty political structure, bureaucracy, culture, religion, and philosophy. As part of the Taihō Code, of 702 AD, and the later
Yōrō Code, the population was required to report regularly for census, a precursor for national conscription. With an understanding of how the population was
distributed, Emperor Mommu introduced a law whereby 1 in 3–4 adult males was drafted into the national military. These soldiers were required to supply their
own weapons, and in return were exempted from duties and taxes. This was one of the first attempts by the Imperial government to form an organized army modeled
after the Chinese system. It was called "Gundan-Sei" (軍団制) by later historians and is believed to have been short-lived.[citation needed]
</item 19>

<item 20>
Heian period
Following Kammu's death in 806 and a succession struggle among his sons, two new offices were established in an effort to adjust the Taika-Taihō administrative
structure. Through the new Emperor's Private Office, the emperor could issue administrative edicts more directly and with more self-assurance than before. The
new Metropolitan Police Board replaced the largely ceremonial imperial guard units. While these two offices strengthened the emperor's position temporarily,
soon they and other Chinese-style structures were bypassed in the developing state. In 838 the end of the imperial-sanctioned missions to Tang China, which had
begun in 630, marked the effective end of Chinese influence. Tang China was in a state of decline, and Chinese Buddhists were severely persecuted, undermining
Japanese respect for Chinese institutions. Japan began to turn inward.
</item 20>
=== END ITEM id=63562cd0facb382b ===
