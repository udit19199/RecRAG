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

=== ITEM id=4be87d0156dd67b7 ===
Gold sentences and facts:
Sentence 0: Paulsdale, in Mount Laurel Township, New Jersey, was the birthplace and childhood home of Alice Paul, a major leader in the Women's suffrage movement in the United States. Paulsdale was designated a National Historic Landmark in 1991.
  Fact 0.0: Paulsdale is in Mount Laurel Township, New Jersey.
  Fact 0.1: Paulsdale was the birthplace of Alice Paul.
  Fact 0.2: Paulsdale was the childhood home of Alice Paul.
  Fact 0.3: Alice Paul was a major leader in the Women's suffrage movement in the United States.
Sentence 1: The National Woman's Party, like the Congressional Union, was under the leadership of Alice Paul, who learned from militant suffragettes in Britain who used a variety of tactics to gain publicity for the cause of suffrage. Paul's strategy was to use publicity to hold the party in power, the Democratic Party and President Woodrow Wilson, responsible for the status of woman suffrage. Starting in January 1917, NWP members known as Silent Sentinels continued their quest for equality by protesting outside the White House.
  Fact 1.0: Paulsdale was designated a National Historic Landmark in 1991.

Retrieved items:
<item 1>
Lilian Turner
Lilian Turner (21 August 1867 – 25 August 1956), born Lilian Wattnall Burwell, was the elder sister of Ethel Turner and the daughter of Bennett George and Sarah
Jane Burwell. Bennett George Burwell died when Lilian was still a young child, and her mother married a widower, Henry Turner, a year later. Both Lilian and
Ethel would later take their step-father's name for their professional writing careers. Sarah and Henry had a daughter, Jeannie Rose (born 1873), but Henry died
suddenly in 1878. The following year, Sarah took her three daughters to Australia, where she met and married Charles Cope in Sydney.
</item 1>

<item 2>
List of first overall WNBA draft picks
The Women's National Basketball Association's first overall pick is the player who is selected first among all eligible draftees by a team during the annual
Women's National Basketball Association (WNBA) Draft. The first pick is awarded to the team that wins the WNBA draft lottery; in most cases, that team had a
losing record in the previous season.
</item 2>

<item 3>
Doris Pack
Doris Pack (born 18 March 1942, Schiffweiler) is a German politician, President of EPP Women ,President of the Robert Schuman Institute and former Member of the
European Parliament 1989-2014. She served as a member of the Bundestag 1974–1983 and 1985–1989. She is a member of the conservative Christian Democratic Union,
part of the European People's Party. Pack is the chair of the EU Committee on Culture and Education (since 2009).
</item 3>

<item 4>
Annette Richardson Dinwoodey
Annette Richardson Dinwoodey (February 17, 1906 – January 21, 2007) was an American radio singer and centenarian. She sang with the Mormon Tabernacle Choir from
1971 to 1973. She was a contralto.
</item 4>

<item 5>
Frances E. Allen
Frances Elizabeth "Fran" Allen (born August 4, 1932) is an American computer scientist and pioneer in the field of optimizing compilers. Allen was the first
female IBM Fellow and in 2006 became the first woman to win the Turing Award. Her achievements include seminal work in compilers, program optimization, and
parallelization. Since 2002, she has been a Fellow Emerita from IBM.
</item 5>

<item 6>
Rosa Maltoni
Rosa Maltoni (married Mussolini; 22 April 1858 - 19 February 1905) was the mother of Italian Fascist founder and leader Benito Mussolini. Maltoni was a Catholic
schoolteacher who married Alessandro Mussolini. After Benito, Rosa had three more children, Arnaldo, Laura, and Edvige. She died of meningitis in 1905.
</item 6>

<item 7>
Glory Johnson
Glory Johnson (born July 27, 1990) is an American-born Montenegrin basketball forward for the Dallas Wings of the Women's National Basketball Association
(WNBA). Born in Colorado Springs, Colorado, she went to Webb School Of Knoxville and played collegiately for the University of Tennessee Lady Vols. She
represents the Montenegro national team internationally.
</item 7>

<item 8>
Azam Taleghani
Born in Iran, Taleghani is the daughter of Ayatollah Mahmoud Taleghani. She served time in prison during the Pahlavi regime. After the Iranian Revolution she
was a member of the Iranian parliament, founded "Jame'e Zanan Mosalman" (Society of Muslim women), and published "Payam e Hajar" Weekly, an Islamic journal
about women and women's rights. In 2003 she protested against the death of Zahra Kazemi. Both in 2001 and 2009, Taleghani submitted her candidacy for Iran's
presidential elections, but, like all women's candidacies, her candidacy was rejected by Iran's Guardian Council .
</item 8>

<item 9>
Pamela Boyd
Pamela Joan "Pam" Boyd-Petroski (born September 27, 1955 in Atlantic City, New Jersey) is an American former handball player who competed in the 1984 Summer
Olympics.
</item 9>

<item 10>
Carol Semple
Semple was born in Sewickley, Pennsylvania. She is from a prominent golfing family; her father served as president of the United States Golf Association (USGA)
in 1974 and 1975. Her mother played competitive golf and served on various USGA committees for many years. At age 16, Carol Semple won her first tournament by
defeating her mother in the finals of the Western Pennsylvania Women's Championship.
</item 10>

<item 11>
Velma Dunn
Velma Clancy Dunn (later "Ploessel", October 9, 1918 – May 8, 2007) was an American diver who competed in the 1936 Summer Olympics.
</item 11>

<item 12>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 12>

<item 13>
Esther Barsel
Esther Barsel (born 17 October 1924, in Raguva, Lithuania; died 6 October 2008, in Johannesburg) was a South African political activist and long-standing member
of the South African Communist Party (SACP). She was a member of both her local African National Congress branch and the SACP's Johannesburg Central Branch.
</item 13>

<item 14>
Susan Paul
Susan Paul (1809–1841) was an African-American abolitionist from Boston, Massachusetts. A primary school teacher and member of the Boston Female Anti-Slavery
Society, Paul also wrote the first biography of an African American published in the United States. The book, "Memoir of James Jackson", was published in 1835.
</item 14>

<item 15>
Ron Ehrenreich
Ron Ehrenreich (born 1950) is an American credit union officer and teacher. He was the Vice-Presidential candidate for the Socialist Party USA in the 1988
United States presidential election, as the running mate of Willa Kenoyer. The ticket received 3,882 votes, 2,587 of the votes came from New Jersey. He has been
the treasurer of the Syracuse Cooperative Federal Credit Union since its opening in 1982. He later ran as a Green Party candidate for Onondaga County, New York
Comptroller in 1999. Ron is married to Sondra Roth, and has two children, Hanah and Sam.
</item 15>

<item 16>
National Renaissance Party (Dominican Republic)
The National Renaissance Party () is a minor political party in the Dominican Republic. It first contested national elections in 1994, when it failed to win a
seat. They again failed to win a seat in 1998, whilst their candidate received less than 1% of the vote in the 2000 presidential elections. For the 2002
elections it was part of the victorious Dominican Revolutionary Party-led alliance. It ran alone in the 2006 elections, but received only 0.1% of the national
vote, failing to win a seat.
</item 16>

<item 17>
Geraldine Ferraro
Geraldine Anne ``Gerry ''Ferraro (August 26, 1935 -- March 26, 2011) was an American attorney and Democratic Party politician who served in the United States
House of Representatives. In 1984, she was the first female vice presidential candidate representing a major American political party.
</item 17>

<item 18>
Basotho National Party
The Basotho National Party is a political party in Lesotho, founded in the 1959 as the Basutoland National Party by Leabua Jonathan. He was Prime Minister from
1965 until the coup of 1986.
</item 18>

<item 19>
Cindy Brown (basketball)
Cynthia Louise "Cindy" Brown (born March 16, 1965) is a retired American women's basketball player, at the college, Olympic and professional levels. Brown was a
member of the USA Basketball team which went on to win a gold medal at the Pan American Games in Indianapolis, Indiana in 1987, and the gold medal at the 1988
Olympics in Seoul. She was also a member of the gold medal winning team for the USA at the 1985 World University Games, and the 1986 World Championship team.
</item 19>

<item 20>
Green Party of the United States
Green Party of the United States Chairperson Green National Committee Founded April 2001; 17 years ago (2001 - 04) Split from Greens / Green Party USA Preceded
by Citizens Party Association of State Green Parties Headquarters 6411 Orchard Avenue, Suite 101, Takoma Park, Maryland 20912 Newspaper Green Pages Youth wing
Young Greens Women's wing National Women's Caucus LGBT wing Lavender Greens Latinx wing Latinx Caucus Black wing Black Caucus Ideology Anti-capitalism
Eco-socialism Green politics Political position Left - wing International affiliation Global Greens Continental affiliation Federation of the Green Parties of
the Americas Colors Green Seats in the Senate 0 / 100 Seats in the House 0 / 435 Governorships 0 / 50 State Upper House Seats 0 / 1,972 State Lower House Seats
2 / 5,411 Territorial Governorships 0 / 6 Territorial Upper Chamber Seats 0 / 97 Territorial Lower Chamber Seats 0 / 91 Other elected offices 156 (2018) Website
gp.org Politics of United States Political parties Elections
</item 20>

<item 21>
Marie Curie
Marie Curie died in 1934, aged 66, at a sanatorium in Sancellemoz (Haute - Savoie), France, of aplastic anemia from exposure to radiation in the course of her
scientific research and in the course of her radiological work at field hospitals during World War I.
</item 21>

<item 22>
Katharine Smith Salisbury
Katharine Smith Salisbury (July 8, 1813 – February 1, 1900) was a sister to Joseph Smith and an early convert in the Latter Day Saint movement.
</item 22>

<item 23>
Annie Esmond
Esmond was born in Surrey, England. She made her stage debut in pantomime in Sheffield in 1891 and later appeared on the American as well as British stage for
many years before going into silent films and later talkies. She became a prolific supporting actress in films, often playing servants and nannies, as in "Dear
Octopus" (1943).
</item 23>

<item 24>
Jean Allemane
Jean Allemane (1843, Sauveterre-de-Comminges, Haute-Garonne – 1935, Herblay in Seine-et-Oise) was a French socialist politician, veteran of the Paris Commune of
1871, pioneer of syndicalism, leader of the Socialist-Revolutionary Workers' Party (POSR) and co-founder of the unified French Section of the Workers'
International (SFIO) in 1905. He was a deputy in the National Assembly of the Third French Republic.
</item 24>

<item 25>
Oldest people
Rank Name Sex Birth date Death date Age Place of death or residence Jeanne Calment 21 February 1875 4 August 1997 122 years, 164 days France Sarah Knauss 24
September 1880 30 December 1999 119 years, 97 days United States Lucy Hannah 16 July 1875 21 March 1993 117 years, 248 days United States Marie - Louise
Meilleur 29 August 1880 16 April 1998 117 years, 230 days Canada 5 Violet Brown 10 March 1900 15 September 2017 117 years, 189 days Jamaica 6 Emma Morano 29
November 1899 15 April 2017 117 years, 137 days Italy 7 Nabi Tajima 4 August 1900 Living 7004428270000000000 ♠ 117 years, 93 days Japan 8 Misao Okawa 5 March
1898 1 April 2015 117 years, 27 days Japan 9 María Capovilla 14 September 1889 27 August 2006 116 years,
</item 25>

<item 26>
National League for Opposing Woman Suffrage
The National League for Opposing Woman Suffrage was founded in London in December 1910 to oppose the extension of the voting franchise to women in the United
Kingdom. It was formed as an amalgamation of the Women's National Anti-Suffrage League and the Men's League for Opposing Woman Suffrage. Its first president was
Lord Cromer, and its executive committee consisted of seven men and seven women. In March 1912 Cromer was replaced by Lord Curzon and Lord Weardale as joint
presidents. It continued the publication of the "Anti-Suffrage Review" produced originally by the Women's National Anti-Suffrage League. In 1912 the first Welsh
branch opened in Bangor, following an upsurge in militant action in the country.
</item 26>

<item 27>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 27>

<item 28>
Gogo Nushi
Gogo Nushi (February 15, 1913 – December 4, 1970) was an Albanian political figure who served in a number of positions in Albania during its socialist period.
</item 28>

<item 29>
Paulsdale
Paulsdale, in Mount Laurel Township, New Jersey, was the birthplace and childhood home of Alice Paul, a major leader in the Women's suffrage movement in the
United States. Paulsdale was designated a National Historic Landmark in 1991.
</item 29>

<item 30>
A League of Their Own
In 1988, Dottie Hinson (Geena Davis) attends the opening of the new All - American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of
Fame. She sees many of her former teammates and friends, prompting a flashback to 1943.
</item 30>

<item 31>
Manon Gropius
Alma Manon Gropius (October 5, 1916 – April 22, 1935) was the daughter of the architect Walter Gropius and the composer and diarist Alma Mahler and the
stepdaughter of the novelist and poet Franz Werfel. She is a "Randfigur" (peripheral person) whose importance lies in her key relationships to major figures: a
muse who inspired the composer Alban Berg as well as Werfel and the Nobel Prize-winning writer Elias Canetti. Manon Gropius is most often cited as the "angel"
and dedicatee of Berg's Violin Concerto (1935).
</item 31>

<item 32>
Lucy Diggs Slowe
In 1922, Slowe was appointed the first Dean of Women at Howard University. She continued in that role at Howard for 15 years until her death. In addition, Slowe
created and led two professional associations to support college administrators.
</item 32>

<item 33>
Hazel Miner
After her death, she became a national American heroine. Her actions were celebrated in a folk ballad and were published in many newspaper and magazine articles
in the subsequent decades.
</item 33>

<item 34>
Norma K. Hemming
Norma Kathleen Hemming (born September 1928 in Ilford, Essex, London, England – d. 4 July 1960 in Melbourne, Australia) was a British-Australian writer of
science fiction and romance novels. She was Australia's first significant female science fiction writer. As N. K. Hemming published twenty stories in the 1950s,
and also wrote and appeared in a series of plays that were performed at Australian science fiction conventions. Under the name Nerina Hilliard, she also wrote 8
romance novels for Mills & Boon. She is now commemorated by the Australian Science Fiction Foundation through the Norma K. Hemming Award, inaugurated at the
World Science Fiction Convention in Melbourne in September 2010.
</item 34>

<item 35>
Genoveva Torres Morales
Saint Genoveva Torres Morales (3 January 1870 – 5 January 1956) was a Spanish Roman Catholic nun who established her own congregation known as the Daughters of
the Sacred Heart of Jesus and of the Holy Angels. She wanted her new congregation to focus on the care of all women. During her life and after her death, she
was referred to as an "Angel of Solitude".
</item 35>

<item 36>
Mary Jane Ward
Mary Jane Ward (August 27, 1905 in Fairmount, Indiana - February 17, 1981, in Tucson, Arizona) was an American novelist whose semi-autobiographical book "The
Snake Pit" was made into an Oscar-winning film.
</item 36>

<item 37>
Natalie Achonwa
Natalie Achonwa (born November 22, 1992) is a Canadian professional basketball player for the Indiana Fever of the Women's National Basketball Association
(WNBA). She played on the Notre Dame Fighting Irish women's basketball team. Achonwa was born in Toronto, Ontario, started playing basketball in Guelph,
Ontario, and is tall.
</item 37>

<item 38>
Republican Party (United States)
Founded in the Northern states in 1854 by anti-slavery activists, modernizers, ex Whigs and ex Free Soilers, the Republican Party quickly became the principal
opposition to the dominant Democratic Party and the briefly popular Know Nothing Party. The main cause was opposition to the Kansas -- Nebraska Act, which
repealed the Missouri Compromise by which slavery was kept out of Kansas. The Northern Republicans saw the expansion of slavery as a great evil. The first
public meeting of the general ``anti-Nebraska ''movement where the name`` Republican'' was suggested for a new anti-slavery party was held on March 20, 1854, in
a schoolhouse in Ripon, Wisconsin. The name was partly chosen to pay homage to Thomas Jefferson's Republican Party.
</item 38>

<item 39>
International Women's Day
After the Socialist Party of America organised a Women's Day on February 28, 1909 in New York, the 1910 International Socialist Woman's Conference suggested a
Women's Day be held annually. After women gained suffrage in Soviet Russia in 1917, March 8 became a national holiday there. The day was then predominantly
celebrated by the socialist movement and communist countries until it was adopted in 1975 by the United Nations.
</item 39>

<item 40>
Frieda Robscheit-Robbins
Frieda S. Robscheit-Robbins (8 June 1888 – 18 December 1973) was a German-born American pathologist who worked closely with George Hoyt Whipple, conducting
research into the use of liver tissue in treatment of pernicious anaemia, co-authoring 21 papers between 1925 and 1930. Whipple received a Nobel Prize in 1934
in recognition of this work, but Robscheit-Robbins was not recognized in this award, although Whipple did share the prize money with her. Had she won the Nobel
Prize alongside Whipple, Robscheit-Robbins would have been the second woman after Marie Curie to win the prestigious international award, and the first American
woman to do so.
</item 40>

<item 41>
Esther Ibanga
Esther Ibanga (born 31 March 1961) is a Nigerian pastor and founder of the "Women Without Walls Initiative". She won the 32nd Niwano Peace Prize for promoting
peace among people of different ethnic groups and religions in Jos, Nigeria.
</item 41>

<item 42>
Ann Arbor, Michigan
Ann Arbor was founded in 1824, named for wives of the village's founders and the stands of Bur Oak trees. The University of Michigan moved from Detroit to Ann
Arbor in 1837, and the city grew at a rapid rate in the early to mid-20th century. During the 1960s and 1970s, the city gained a reputation as a center for
left-wing politics. Ann Arbor became a focal point for political activism and served as a hub for the civil-rights movement and anti-Vietnam War movement, as
well as various student movements.
</item 42>

<item 43>
National Woman's Party
The National Woman's Party, like the Congressional Union, was under the leadership of Alice Paul, who learned from militant suffragettes in Britain who used a
variety of tactics to gain publicity for the cause of suffrage. Paul's strategy was to use publicity to hold the party in power, the Democratic Party and
President Woodrow Wilson, responsible for the status of woman suffrage. Starting in January 1917, NWP members known as Silent Sentinels continued their quest
for equality by protesting outside the White House.
</item 43>

<item 44>
Ella Grasso
Ella Tambussi Grasso (May 10, 1919 – February 5, 1981) was an American politician and member of the Democratic Party who served as the 83rd Governor of
Connecticut from January 8, 1975, to December 31, 1980. She was the first woman elected to this office and the first woman to be elected governor of a U.S.
state without having been the spouse or widow of a former governor. She resigned as Governor due to her battle with ovarian cancer.
</item 44>

<item 45>
Matilde Zimmermann
Matilde Zimmermann (born September 6, 1943) is an American author and professor who ran as the Socialist Workers Party candidate for United States Vice
President in 1980. The party had three different Presidential candidates that year, Andrew Pulley, Richard H. Congress and Clifton DeBerry depending on the
state. She was at the time a writer for the party newspaper "The Militant". Zimmermann also ran as an alternate vice presidential candidate for Andrea Gonzales
in some states in 1984; Melvin T. Mason was the presidential candidate.
</item 45>

<item 46>
The Goddess of Sagebrush Gulch
The Goddess of Sagebrush Gulch is a 1912 American short silent Western film directed by D. W. Griffith and starring Blanche Sweet.
</item 46>

<item 47>
Flora L. Thornton
Flora Laney Thornton (November 1, 1913 – May 7, 2010) was an American Broadway actress and philanthropist from Los Angeles, California.
</item 47>

<item 48>
Betty Friedan
Betty Friedan ( February 4, 1921 – February 4, 2006) was an American feminist writer and activist. A leading figure in the women's movement in the United
States, her 1963 book The Feminine Mystique is often credited with sparking the second wave of American feminism in the 20th century. In 1966, Friedan
co-founded and was elected the first president of the National Organization for Women (NOW), which aimed to bring women "into the mainstream of American society
now [in] fully equal partnership with men."
</item 48>

<item 49>
Minnie Cumnock Blodgett
Minnie Cumnock Blodgett (1862–1931) graduated from Vassar College in 1884, later becoming a trustee (1917–1931). She is the mother of Katharine Blodgett Hadley
(VC '20), who was also a Vassar trustee (1942–1954), and was chairman of the Board (1945–1952).
</item 49>

<item 50>
Laura Hope Crews
Laura Hope Crews (December 12, 1879 -- November 12, 1942) was a leading actress of the American stage in the first decades of the 20th century who is best
remembered today for her later work as a character actress in motion pictures of the 1930s. Her best - known film role was Aunt Pittypat in Gone with the Wind.
</item 50>

<item 51>
Grace Fernald
Grace Maxwell Fernald (November 29, 1879 – January 16, 1950) was an educational psychologist and influential figure in early twentieth century literacy
education. Fernald established "the first clinic for remedial instruction in 1921 at the University of California, Los Angeles". Tracing tactile learning
tendencies back to Quintilian, Séguin, and Montessori, Fernald's kinesthetic spelling and reading method prompted struggling students to trace words. Years of
research culminated in 1943 with her classic work, "Remedial Techniques in Basic School Subjects". The popular kinesthetic method anchors modern instruction in
the areas of special education and remedial reading. Kinesthetic learning is also included as one of Howard Gardner's multiple intelligences. Fernald's notion
of incorporating the physical with the auditory, verbal, and visual elements of reading instruction, now known as "VAKT", multimodal learning, or multisensory
imagery, continues to guide educators today.
</item 51>

<item 52>
Eugene V. Debs
Eugene Victor Debs (November 5, 1855 – October 20, 1926) was an American socialist, political activist, trade unionist, one of the founding members of the
Industrial Workers of the World (IWW) and five times the candidate of the Socialist Party of America for President of the United States. Through his
presidential candidacies as well as his work with labor movements, Debs eventually became one of the best-known socialists living in the United States.
</item 52>

<item 53>
Mary E. Switzer
Mary Elizabeth Switzer (February 16, 1900 - October 16, 1971) was an American public administrator and social reformer. She is best remembered for her work on
the 1954 Vocational Rehabilitation Act, which provided a great expansion of vocational rehabilitation service for people with disabilities. She publicized the
government's growing role in vocational rehabilitation and encouraged expansion of vocational rehabilitation projects among non-governmental organizations.
</item 53>

<item 54>
Georgia O'Keeffe
Georgia Totto O'Keeffe (November 15, 1887 -- March 6, 1986) was an American artist. She was best known for her paintings of enlarged flowers, New York
skyscrapers, and New Mexico landscapes. O'Keeffe has been recognized as the ``Mother of American modernism ''.
</item 54>

<item 55>
You Wenhui
You Wenhui (; born October 20, 1979 in Shanghai) is a female Chinese beach volleyball player who competed in the 2004 Summer Olympics.
</item 55>

<item 56>
Know Nothing
The Native American Party, renamed the American Party in 1855 and commonly known as the Know Nothing movement, was an American nativist political party that
operated nationally in the mid-1850s. It was primarily anti-Catholic, xenophobic, and hostile to immigration, starting originally as a secret society. The
movement briefly emerged as a major political party in the form of the American Party. Adherents to the movement were to reply ``I know nothing ''when asked
about its specifics by outsiders, thus providing the group with its common name.
</item 56>

<item 57>
Mary Birdsall
Mary B. Thistlethwaite Birdsall (1828–1894) was born in Pennsylvania to English immigrants. She grew up on a farm near Richmond, Indiana, where she married
Thomas Birdsall in 1848. They had three sons together. She was a journalist, a suffragist, and a temperance worker. She began her journalism career as the
woman's editor at the "Indiana Farmer" newspaper. For about five years she owned "The Lily", a newspaper for women, which she purchased from suffragist Amelia
Bloomer in 1854. She helped organize the second women's rights convention in Indiana. At that Indiana Convention in 1852, she was elected to be secretary for
the newly formed Indiana Woman's Suffrage Association (IWSA), eventually becoming president of the organization. Birdsall was a vice-president at the fourth
National Women's Rights Convention in Cleveland, Ohio, in 1853. She was among the first three women to address the Indiana legislature to present the 1859
Women's Rights Petition, speaking for a half-hour in support of women's suffrage.
</item 57>

<item 58>
Ona Munson
Ona Munson (born Owena Wolcott; June 16, 1903 -- February 11, 1955) was an American actress perhaps best known for her portrayal of madam Belle Watling in Gone
with the Wind (1939).
</item 58>

<item 59>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 59>

<item 60>
Hermine Kittel
Hermine Kittel (December 2, 1879 – April 7, 1948) was an Austrian contralto from Vienna. She studied singing with Amalie Materna in Vienna. She made her
operatic debut in 1897 in Ljubljana. Kittle first sang under Gustav Mahler at the Vienna Hofoper (Vienna State Opera) and later premiered in a revision of
"Ariadne auf Naxos". She sang at the Bayreuth Festival in 1902 and 1908, where she sang Erda in "Der Ring des Nibelungen". She also sang at the Salzburg
Festival, where she often played Marcellina in "The Marriage of Figaro".
</item 60>

<item 61>
Néria Lúcio Buzatto
Néria Lúcio Buzatto (born January 13, 1980, in Monte Santo de Minas) is a lawyer and politician of Brazil. She is affiliated with the Workers Party (Partido dos
Trabalhadores) (PT). She was a councilor in Patrocinio Paulista, she served for 2 terms and is currently vice mayor of Patrocinio Paulista. She was the first
woman to be elected vice mayor of Patrocinio Paulista and the first African-Brazilian to be councilor and mayor of this town. Her mandate was the year of 2007.
</item 61>

<item 62>
Virginia Patton
Virginia Ann Patton (born June 25, 1925) is an American retired businesswoman and former actress. After appearing in several films in the early 1940s, she was
cast in her most well - known role as Ruth Dakin Bailey in Frank Capra's It's a Wonderful Life (1946). In 1949, Patton retired from acting, with her final film
credit being The Lucky Stiff (1949).
</item 62>

<item 63>
Florence Meyer
She was born in New York City, the eldest daughter of Eugene Meyer (1875–1959), future publisher of the Washington Post, and Agnes Elizabeth (Ernst) Meyer
(1887–1970). Her younger sister was the future Washington Post publisher Katharine Graham. Her father was Jewish and her mother was Lutheran, from a family of
German descent. Along with her four siblings, she was baptized as a Lutheran but attended an Episcopal church.
</item 63>

<item 64>
Lourene George
Lourene Walker Barto (née Lourene Walker George; July 1, 1913 – July 23, 2004) is a former Republican member of the Pennsylvania House of Representatives.
</item 64>

<item 65>
William Cooper Nell
William Cooper Nell (December 16, 1816 – May 25, 1874) was an African-American abolitionist, journalist, publisher, author, and civil servant of Boston,
Massachusetts, who worked for integration of schools and public facilities in the state. Writing for abolitionist newspapers "The Liberator" and "The North
Star", he helped publicize the anti-slavery cause. He published the "North Star" from 1847 to 18xx, moving temporarily to Rochester, New York.
</item 65>

<item 66>
Aleka Papariga
Alexandra "Aleka" Papariga (née Drosou; ; born 5 November 1945) is a communist Greek politician who served the Communist Party of Greece (KKE) as its General
Secretary from 1991 to 2013. She is the first woman who has taken on the office of the General Secretary of the Central Committee of KKE, and thus becoming the
first woman to head a major political party in Greece.
</item 66>

<item 67>
Eleanor Greatorex
Eleanor Greatorex was born in 1854 in New York City. Her mother was Eliza Pratt Greatorex and her sister, Kathleen Greatorex.
</item 67>

<item 68>
Women's suffrage
Women's political status without the vote was promoted by the National Council of Women of Canada from 1894 to 1918. It promoted a vision of ``transcendent
citizenship ''for women. The ballot was not needed, for citizenship was to be exercised through personal influence and moral suasion, through the election of
men with strong moral character, and through raising public - spirited sons. The National Council position was integrated into its nation - building program
that sought to uphold Canada as a White settler nation. While the women's suffrage movement was important for extending the political rights of White women, it
was also authorized through race - based arguments that linked White women's enfranchisement to the need to protect the nation from`` racial degeneration.''
</item 68>

<item 69>
Mary Katharine Brandegee
Mary Katharine "Kate" Brandegee (October 28, 1844 – April 3, 1920) was an American botanist known for her comprehensive studies of flora in California.
</item 69>

<item 70>
William Bross Lloyd
William Bross Lloyd (February 24, 1875 – June 30, 1946) was an American attorney and political activist. The oldest son of the muckraking journalist Henry
Demarest Lloyd and Jessie Bross, daughter of "Chicago Tribune" founder William Bross, William Bross Lloyd is best remembered as a founding member and financial
angel of the fledgling Communist Labor Party of America, forerunner of the Communist Party USA.
</item 70>

<item 71>
1920 United States presidential election
Socialist Party candidate Eugene V. Debs received 913,664 popular votes (3.4 percent), despite the fact that he was in prison at the time for advocating
non-compliance with the draft during World War I. This was the largest number of popular votes ever received by a Socialist Party candidate in the United
States, although not the largest percentage of the popular vote. Debs received double this percentage in the election of 1912. The 1920 election was Debs' fifth
and last attempt to become president.
</item 71>

<item 72>
Maya Pedersen-Bieri
Maya Pedersen-Bieri (born 27 November 1972 in Spiez) is a Swiss-Norwegian skeleton racer who has competed since 1995. She won the gold medal in the women's
skeleton event at the 2006 Winter Olympics in Turin. She retired from the sport in 2010 before returning to compete for Norway (the country of her husband and
coach, Snorre Pedersen) in 2016, becoming at the oldest woman to start a World Cup race when she returned to the top level of skeleton in 2017. She is listed in
the International Bobsleigh and Skeleton Federation athlete registration system as Maya Pedersen.
</item 72>

<item 73>
Margaret Keyes
Margaret Naumann Keyes (March 4, 1918 – October 14, 2015) was an American academic and heritage preserver. She was a professor of Home Economics at the
University of Iowa and is a nationally recognized leader in the field of heritage conservation, best known for her work to preserve the Iowa Old Capitol
Building.
</item 73>

<item 74>
Connie Clausen
Connie Clausen (born Constance Clausen on June 11, 1923, in Menasha, Wisconsin, and died September 7, 1997, in New York City) was an actress, author, and
literary agent.
</item 74>

<item 75>
Jessie Woodrow Wilson Sayre
Jessie Woodrow Wilson Sayre (August 28, 1887 – January 15, 1933) was a daughter of US President Woodrow Wilson and Ellen Louise Axson. She was a political
activist, and "She worked vigorously for women's suffrage, social issues, and to promote her father's call for a League of Nations, and emerged as a force in
the Massachusetts Democratic Party."
</item 75>

<item 76>
A Jury of Her Peers
"A Jury of Her Peers", written in 1917, is a short story by Susan Glaspell, loosely based on the 1900 murder of John Hossack (not the famed abolitionist), which
Glaspell covered while working as a journalist for the Des Moines Daily News. It is seen as an example of early feminist literature because two female
characters are able to solve a mystery that the male characters cannot. They are aided by their knowledge of women's psychology.
</item 76>

<item 77>
Barbara Pittman
Barbara Pittman (April 6, 1938 – October 29, 2005) was an American singer, one of the few female singers to record at Sun Studio. As a young teenager, she
recorded some demos of songs for others. Pittman's most popular recordings include "I Need A Man" on the Sun label and "Two Young Fools In Love", released on
Sam Phillips' International label.
</item 77>

<item 78>
The Feminine Mystique
The Feminine Mystique is a book written by Betty Friedan which is widely credited with sparking the beginning of second - wave feminism in the United States. It
was published on February 19, 1963 by W.W. Norton.
</item 78>

<item 79>
United States presidential nominating convention
In 1831 the Anti-Masonic Party convened in Baltimore, Maryland to select a single presidential candidate agreeable to the whole party leadership in the 1832
presidential election. The National Republican and Democratic Parties soon followed suit.
</item 79>

<item 80>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 80>

<item 81>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 81>

<item 82>
Margaret Mayo (playwright)
Margaret Mayo, born Lillian Elizabeth Slatten (November 19, 1882 in Brownsville, Illinois – February 25, 1951), was an American actress, playwright and
screenwriter.
</item 82>

<item 83>
Vance C. McCormick
Vance Criswell McCormick (June 19, 1872 – June 16, 1946) was an American politician and prominent businessman from Harrisburg, Pennsylvania. He served as mayor
of Harrisburg from 1902 to 1905 and as United States Democratic National Committee chairman from 1916 to 1919. He was appointed chair of the American delegation
at the Treaty of Versailles in 1919, under President Woodrow Wilson.
</item 83>

<item 84>
Amanda Cinalli
Amanda Cinalli (born May 10, 1986, in Cleveland, Ohio) is an American soccer forward who played for Atlanta Beat of Women's Professional Soccer, Chicago Red
Stars in Women's Premier Soccer League Elite and was a member of the United States U-23 women's national soccer team. She attended Laurel School in Shaker
Heights, Ohio, and Notre Dame University
</item 84>

<item 85>
Party for the Netherlands
Party for the Netherlands () (PVN) is a Dutch right-wing Fortuynist political party founded in August 2006 by Hilbrand Nawijn, a member of the Dutch House of
Representatives.
</item 85>

<item 86>
Silent Sentinels
The Silent Sentinels were a group of women in favor of women's suffrage organized by Alice Paul and the National Woman's Party. They protested in front of the
White House during Woodrow Wilson's presidency starting on January 10, 1917. The Silent Sentinels started to protest after a meeting with the president on
January 9, 1917, during which he told the women to ``concert public opinion on behalf of women's suffrage. ''The women protested for six days a week until June
4, 1919 when the Nineteenth Amendment to the United States Constitution was passed both by the House of Representatives and the Senate.
</item 86>

<item 87>
Mary Anning
After her death in 1847, her unusual life story attracted increasing interest. An uncredited author in All the Year Round, edited by Charles Dickens, wrote of
her in 1865 that ``(t) he carpenter's daughter has won a name for herself, and has deserved to win it. ''It has often been claimed that her story was the
inspiration for the 1908 tongue - twister`` She sells seashells on the seashore'' by Terry Sullivan. In 2010, one hundred and sixty - three years after her
death, the Royal Society included Anning in a list of the ten British women who have most influenced the history of science.
</item 87>

<item 88>
Jean Grossholtz
Thelma Jean Grossholtz (born April 17, 1929) "Professor Emeritus of Politics and Women's Studies" at Mount Holyoke College in South Hadley, Massachusetts. Jean
is a feminist-activist whose dedication and expertise on social justice issues—poverty, water, food, and the effects of globalization, to name a few—have made
her a legend on the Mount Holyoke campus, in the Pioneer Valley of Massachusetts where she resides, and beyond.
</item 88>

<item 89>
Ann Hampton Callaway
Ann Hampton Callaway (born May 30, 1958) is a jazz singer, songwriter, and actress. She wrote and sang the theme song for the TV series The Nanny.
</item 89>

<item 90>
Socialist Party of Oregon (Columbia County, Oregon)
The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare. The first year (1914) it went mainstream, the Socialist party had 27
more registered members than the Prohibition Party, who were some members of the Suffrage movement. The Socialist party was similar to the Progressive Party in
the county, as it tried from the outskirts of government to make change. While Socialism failed its first year, it still received attention from the press who
was aware of the October Revolution (1918) in Russia (Now the Soviet Union) by a similarly named government led by Vladimir Lenin.
</item 90>

<item 91>
Helen Pitts Douglass
Helen Pitts Douglass (1838–1903) was an American suffragist and abolitionist, known for being the second wife of Frederick Douglass. She also created the
Frederick Douglass Memorial and Historical Association.
</item 91>

<item 92>
Josephine Hutchinson
Josephine Hutchinson (October 12, 1903 – June 4, 1998) was an American actress. She acted in several theater plays and films.
</item 92>

<item 93>
Hilda Crosby Standish
Hilda Crosby Standish (1902 – June 1, 2005) was a pioneer in the birth control movement in the state of Connecticut. In 1935, she became medical director of the
Maternal Health Center in Hartford, the state's first birth control clinic. Dr. Standish was inducted into the Connecticut Women's Hall of Fame in 1994.
</item 93>

<item 94>
Yoko Matsuoka McClain
Yoko Matsuoka McClain (January 1, 1924 – November 2, 2011) was a Japanese-born American professor of Japanese language and literature at the University of
Oregon. She was the granddaughter of Japanese novelist, Natsume Sōseki, from her maternal lineage.
</item 94>

<item 95>
Sinead Farrelly
Sinead Louise Farrelly (born November 16, 1989) is a retired American professional soccer midfielder. She previously played for Boston Breakers of the National
Women's Soccer League. In 2011, she played for the Philadelphia Independence of the WPS and was a member of the United States U-23 women's national soccer team.
She was selected by the Philadelphia Independence as the No. 2 overall pick in the 2011 WPS Draft from University of Virginia. She was a Hermann Trophy
semifinalist in 2009.
</item 95>

<item 96>
Diana E. H. Russell
Diana E. H. Russell (born 6 November 1938) is a feminist writer and activist. Born and raised in Cape Town, South Africa, she moved to England in 1957, and then
to the United States in 1961. For the past 45 years she has been engaged in research on sexual violence against women and girls. She has written numerous books
and articles on rape, including marital rape, femicide, incest, misogynist murders of women, and pornography. For "The Secret Trauma", she was co-recipient of
the 1986 C. Wright Mills Award. She was also the recipient of the 2001 Humanist Heroine Award from the American Humanist Association. She was also an organizer
of the First International Tribunal on Crimes against Women, in Brussels in March 1976.
</item 96>

<item 97>
Hillary Clinton
Raised in the Chicago suburb of Park Ridge, Clinton graduated from Wellesley College in 1969 and earned a Juris Doctor from Yale Law School in 1973. After
serving as a congressional legal counsel, she moved to Arkansas and married future president Bill Clinton in 1975; the two had met at Yale. In 1977, she
co-founded Arkansas Advocates for Children and Families. She was appointed the first female chair of the Legal Services Corporation in 1978, and became the
first female partner at Little Rock's Rose Law Firm the following year. As First Lady of Arkansas, she led a task force whose recommendations helped reform
Arkansas's public schools.
</item 97>

<item 98>
Women's suffrage in the United Kingdom
Women's suffrage in the United Kingdom was a movement to fight for women's right to vote. It finally succeeded through two laws in 1918 and 1928. It became a
national movement in the Victorian era. Women were not explicitly banned from voting in Great Britain until the 1832 Reform Act and the 1835 Municipal
Corporations Act. In 1872 the fight for women's suffrage became a national movement with the formation of the National Society for Women's Suffrage and later
the more influential National Union of Women's Suffrage Societies (NUWSS). As well as in England, women's suffrage movements in Wales and other parts of the
United Kingdom gained momentum. The movements shifted sentiments in favour of woman suffrage by 1906. It was at this point that the militant campaign began with
the formation of the Women's Social and Political Union (WSPU).
</item 98>

<item 99>
Anna Claypoole Peale
Anna Claypoole Peale was born on March 6, 1791, in Philadelphia, Pennsylvania, to James Peale (1749–1831) and Mary Chambers Claypoole Peale (1753–1829). Anna
was the fourth of six children, and the third daughter. Her siblings were: Jane Ramsay (1785–1834), Maria (1787–1866), James Jr. (1789–1876), Margaretta
Angelica (1795–1882), Sarah Miriam (Sally) (1800–1885) and Eleanor. Anna was the only child to carry the Claypoole name, and used it throughout her career.
</item 99>

<item 100>
Phillida Bunkle
Phillida Bunkle (born 1944) is a former New Zealand politician. She represented the Alliance in Parliament from to 2002, when she retired. Bunkle was for many
years a lecturer at Victoria University.
</item 100>
=== END ITEM id=4be87d0156dd67b7 ===

=== ITEM id=6e3094f017b0ecb0 ===
Gold sentences and facts:
Sentence 0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
  Fact 0.0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States.
  Fact 0.1: WDXQ is currently owned by John Timms.
  Fact 0.2: WDXQ is owned through licensee Central Georgia Radio LLC.
  Fact 0.3: WDXQ's programming is duplicated by FM translator W244CL.
  Fact 0.4: FM translator W244CL operates at 96.7 MHz.
Sentence 1: ``The Devil Went Down to Georgia ''Single by Charlie Daniels from the album Million Mile Reflections B - side`` Rainbow Ride'' Released May 21, 1979 Genre Bluegrass, country, country rock Length 3: 34 Label Epic Songwriter (s) Charlie Daniels Tom Crain ``Taz ''DiGregorio Fred Edwards Charles Hayward James W. Marshall Producer (s) John Boylan Charlie Daniels singles chronology`` Trudy'' (1978) ``The Devil Went Down to Georgia ''(1979)`` Mississippi'' (1979) ``Trudy ''(1978)`` The Devil Went Down to Georgia'' (1979) ``Mississippi ''(1979)
  Fact 1.0: 'The Devil Went Down to Georgia' is a single by Charlie Daniels from the album Million Mile Reflections.
  Fact 1.1: The B-side of 'The Devil Went Down to Georgia' is 'Rainbow Ride'.
  Fact 1.2: 'The Devil Went Down to Georgia' was released May 21, 1979.
  Fact 1.3: 'The Devil Went Down to Georgia' has the genres bluegrass, country and country rock.
  Fact 1.4: 'The Devil Went Down to Georgia' has a length of 3:34.
  Fact 1.5: 'The Devil Went Down to Georgia' is on the Epic label.
  Fact 1.6: The songwriters of 'The Devil Went Down to Georgia' are Charlie Daniels, Tom Crain, Taz DiGregorio, Fred Edwards, Charles Hayward and James W. Marshall.
  Fact 1.7: The producers of 'The Devil Went Down to Georgia' are John Boylan and Charlie Daniels.
  Fact 1.8: Charlie Daniels' singles chronology lists 'Trudy' (1978), then 'The Devil Went Down to Georgia' (1979), then 'Mississippi' (1979).

Retrieved items:
<item 1>
Pauvres Diables
"Pauvres Diables" is a song by Julio Iglesias recorded in 1979. The song is also commonly known as "Vous les femmes" based on the opening lyrics. The song was
also recorded in Spanish language by Iglesias as "Pobre diablo".
</item 1>

<item 2>
The Needle and the Damage Done
``The Needle and the Damage Done ''is a song by Neil Young that describes the destruction caused by the heroin addiction of musicians he knew. Though not
specifically about him, the song was inspired by the heroin addiction of his friend and Crazy Horse bandmate Danny Whitten. It previews the theme of the
Tonight's the Night album that reflects Young's grief over the heroin overdose and death of both Whitten and Bruce Berry, a roadie for Young and Crazy Horse.
</item 2>

<item 3>
Paint It Black
The song plays during the end credits of the films Full Metal Jacket and The Devil's Advocate. In TV, it was used as the opening theme song to the series Tour
of Duty and for the end credits to part five of The Vietnam War documentary series. It was featured in the Call of Duty: Black Ops III and The Mummy trailers.
The Pittsburgh Pirates of Major League Baseball use the song as part of their ``Black Out ''promotions. An orchestral arrangement of the song has been used in
multiple episodes of the TV series Westworld. R&B singer Ciara would later cover the song for the soundtrack of the 2015 film The Last Witch Hunter.
</item 3>

<item 4>
The Devil Went Down to Georgia
``The Devil Went Down to Georgia ''Single by Charlie Daniels from the album Million Mile Reflections B - side`` Rainbow Ride'' Released May 21, 1979 Genre
Bluegrass, country, country rock Length 3: 34 Label Epic Songwriter (s) Charlie Daniels Tom Crain ``Taz ''DiGregorio Fred Edwards Charles Hayward James W.
Marshall Producer (s) John Boylan Charlie Daniels singles chronology`` Trudy'' (1978) ``The Devil Went Down to Georgia ''(1979)`` Mississippi'' (1979) ``Trudy
''(1978)`` The Devil Went Down to Georgia'' (1979) ``Mississippi ''(1979)
</item 4>

<item 5>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 5>

<item 6>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 6>

<item 7>
Write This Down (band)
Write This Down is an American Christian rock band from Minneapolis, Minnesota. Formed in 2005, the band consists of vocalists and guitarists Nate Rockwell and
Mike Kuwica, bassist Nick Lombardo and drummer Chad Nichols. Their music has been featured on Internet-based radio stations, receiving regular rotation on
RadioU and ChristianRock.Net. On May 10, 2010, their album, "Write This Down", peaked at No. 45 on "Billboard's" Christian Albums chart.
</item 7>

<item 8>
I Sang Dixie
"I Sang Dixie" is a song written and recorded by American country music artist Dwight Yoakam. It was released in October 1988 as the second single from his
album "Buenas Noches from a Lonely Room". In 1989, "I Sang Dixie" went to number one on the US Country chart.
</item 8>

<item 9>
Smokey and the Bandit
The theme music, ``East Bound and Down '', was sung and co-written by Reed (credited under his birth name, Jerry Hubbard) and Dick Feller. It became Reed's
signature song and is found on multiple albums, including Country Legends and his live album Jerry Reed: Live Still. In 1991 it was arranged for orchestra by
Crafton Beck and recorded by Erich Kunzel and the Cincinnati Pops Orchestra for their album Down on the Farm. Several other groups, such as US rock band Tonic,
have also covered it. Reed also penned and performed the song for the opening credits, entitled`` The Legend'', which tells of some of The Bandit's escapades
prior to the events of the film, and the ballad ``The Bandit '', which features in several versions in the movie and on the soundtrack. Reed's hit
notwithstanding, Bill Justis is the first name on the credits for the soundtrack as he composed and arranged original music throughout the film. Musicians such
as Beegie Adair and George Tidwell played on the soundtrack as part of long careers in music.
</item 9>

<item 10>
The Devil Went Down to Georgia
The song is written in the key of D minor. Vassar Clements originally wrote the basic melody an octave lower, in a tune called ``Lonesome Fiddle Blues
''released on Clements' self - titled 1975 album on which Charlie Daniels played guitar. The Charlie Daniels Band moved it up an octave and put words to it. The
song's verses are closer to being spoken rather than sung (i.e., recitation), and tell the story of a boy named Johnny, in a variant on the classic deal with
the Devil. The performances of Satan and Johnny are played as instrumental bridges. The song was the band's biggest hit, reaching number three on the Billboard
Hot 100. It is featured in the 1980 film Urban Cowboy, whose choreographer, Patsy Swayze, claims that she set the song's tempo.`` How fast can you dance it?''
Daniels asked. ``How fast can you play it? ''Swayze replied, but considering that the song was recorded in December 1978 and Urban Cowboy was filmed in 1979, it
would have been impossible for Swayze to set the recorded song's tempo.
</item 10>
=== END ITEM id=6e3094f017b0ecb0 ===
