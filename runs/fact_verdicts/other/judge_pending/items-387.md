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

=== ITEM id=04649bee63e65a9f ===
Gold sentences and facts:
Sentence 0: Nelson Algren (March 28, 1909 – May 9, 1981) was an American writer.
  Fact 0.0: Nelson Algren was born March 28, 1909.
  Fact 0.1: Nelson Algren died May 9, 1981.
  Fact 0.2: Nelson Algren was an American writer.
Sentence 1: Nathanael West (born Nathan Weinstein; October 17, 1903 – December 22, 1940) was an American author, screenwriter and satirist.
  Fact 1.0: Nathanael West was born Nathan Weinstein.
  Fact 1.1: Nathanael West was born October 17, 1903.
  Fact 1.2: Nathanael West died December 22, 1940.
  Fact 1.3: Nathanael West was an American author.
  Fact 1.4: Nathanael West was an American screenwriter.
  Fact 1.5: Nathanael West was an American satirist.

Retrieved items:
<item 1>
Vann Nath
Vann Nath (Khmer: វ៉ាន់ណាត ; 1946 – September 5, 2011) was a Cambodian painter, artist, writer, and human rights activist who was one of a diverse group of
writers from 22 countries to receive the prestigious Lillian Hellman/Hammett Award, which recognizes courage in the face of political persecution—which he faced
during the Khmer Rouge.

 He was the eighth Cambodian to win the award since 1995.
</item 1>

<item 2>
A Walk on the Wild Side
A Walk on the Wild Side is a 1956 novel by Nelson Algren, most often quoted as the source for Algren's "three rules of life": "Never play cards with a man
called Doc.

 Never eat at a place called Mom's.

 Never sleep with a woman whose troubles are worse than your own."
</item 2>

<item 3>
Romeo Nelson
Iromeio "Romeo" Nelson (March 12, 1902 – May 17, 1974) was an American boogie woogie pianist whose recordings from 1929 are regarded as some of the finest, and
certainly the fastest, boogie woogie showpieces on record.
</item 3>

<item 4>
Fearless Frank
Fearless Frank is a 1967 film directed by Philip Kaufman.

 It is notable as the film debut of Jon Voight.

 Voight plays a murdered drifter who gets reanimated and turned into a superhero by a scientist (Severn Darden).

 Other notable cast members include "The Man With the Golden Arm" author Nelson Algren as a mobster named Needles, and "Word Jazz" vocal artist Ken Nordine as
the narrator, credited as "The Stranger."
</item 4>

<item 5>
Leonard Cohen
Leonard Norman Cohen {'1': ", '2': ", '3': ", '4': "} (September 21, 1934 – November 7, 2016) was a Canadian singer, songwriter, musician, poet, novelist, and
painter.

 His work explored religion, politics, isolation, sexuality, and personal relationships.

 Cohen was inducted into the Canadian Music Hall of Fame, the Canadian Songwriters Hall of Fame, and the Rock and Roll Hall of Fame.

 He was a Companion of the Order of Canada, the nation's highest civilian honor.

 In 2011, Cohen received one of the Prince of Asturias Awards for literature and the ninth Glenn Gould Prize.
</item 5>

<item 6>
Bernard Malamud
Bernard Malamud (April 26, 1914 – March 18, 1986) was an American novelist and short story writer.

 Along with Saul Bellow and Philip Roth, he was one of the best known American Jewish authors of the 20th century.

 His baseball novel, "The Natural", was adapted into a 1984 film starring Robert Redford.

 His 1966 novel "The Fixer" (also filmed), about antisemitism in Tsarist Russia, won both the National Book Award and the Pulitzer Prize.
</item 6>

<item 7>
Kim Edwards
Kim Edwards (born May 4, 1958) is an American author and educator.

 She was born in Killeen, Texas, grew up in the Finger Lakes region of upstate New York, and graduated from Colgate University and The University of Iowa, where
she earned an MFA in fiction and an MA in linguistics.

 She is the author of a story collection, "The Secrets of a Fire King", which was a finalist for the PEN/Hemingway Award; her stories have been published in
"The Paris Review, Story, Ploughshares, Zoetrope", and many other periodicals.

 She has received many awards for the short story as well, including a Pushcart Prize, the National Magazine Award, the Nelson Algren Award, and inclusion in
both "The Best American Short Stories" and the Symphony Space program ‘Selected Shorts.’

 She is the recipient of a Whiting Writers’ Award, as well as grants from the Pennsylvania and Kentucky Arts Councils, the Kentucky Foundation for Women, and
the National Endowment for the Arts.
</item 7>

<item 8>
Sam Alvey
Samuel Alvey (born May 6, 1986) is an American mixed martial artist currently competing in the Middleweight division of the Ultimate Fighting Championship.

 A professional MMA competitor since 2008, Alvey has also formerly competed for Bellator, King of the Cage, the MFC, and was a contestant on .

 As of March 2017, Alvey is #14 in the official UFC Middleweight Rankings.
</item 8>

<item 9>
Nelson Algren
Nelson Algren (March 28, 1909 – May 9, 1981) was an American writer.

 He may be best known for "The Man with the Golden Arm", a 1949 novel that won the National Book Award and was adapted as a 1955 film of the same name.
</item 9>

<item 10>
Andrew Glaze
Andrew Glaze (April 21, 1920 – February 7, 2016) was an American poet, playwright and novelist.

 Much of Glaze's poetry reflects his coming of age in the South, and his eventual return there.

 He also lived and wrote in New York City for 31 years.

 In New York City he became part of a circle of poets that included Oscar Williams, Norman Rosten, John Ciardi and William Packard.
</item 10>

<item 11>
Haniel Long
Haniel Clark Long (March 9, 1888 – October 17, 1956) was an American poet, novelist, publisher and academic.

 He is best known for his novella, "Interlinear to Cabeza de Vaca" (1936), a fictionalized account of the true story of a Spanish conquistador in 16th century
North America.
</item 11>

<item 12>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 12>

<item 13>
The Man with the Golden Arm
The Man with the Golden Arm is a 1955 American drama film with elements of film noir, based on the novel of the same name by Nelson Algren, which tells the
story of a drug addict who gets clean while in prison, but struggles to stay that way in the outside world.

 Although the addictive drug is never identified in the film, according to the American Film Institute "most contemporary and modern sources assume that it is
heroin", in contrast to Algren's book which named the drug as morphine.

 The film stars Frank Sinatra, Eleanor Parker, Kim Novak, Arnold Stang and Darren McGavin.

 It was adapted for the screen by Walter Newman, Lewis Meltzer and Ben Hecht (uncredited), and directed by Otto Preminger.

 The film's initial release sparked controversy due to its serious, in-depth treatment of the then-taboo subject of drug addiction.
</item 13>

<item 14>
Chicago: City on the Make
Chicago: City on the Make is an essay by Nelson Algren published in 1951.

 Initially greeted with scorn by critics and newspaper editors in the city of its gaze (The "Chicago Daily News" famously called it a "Case for Ra(n)t
Control"), it is now widely regarded by scholars as the definitive prose portrait of the city of Chicago, although it has never rivaled the literary status of
Carl Sandburg's 1916 poem "Chicago."

 Algren leans heavily on the imagery and themes developed by Sandburg, to whom Algren dedicated the book.

 Curiously, he also quietly leans upon a poem about New York called "The City" by Ben Maddow, from whom Algren lifted powerful images of urban life.

 Subsequent portraits of Chicago, such as Studs Terkel's 1985 "Chicago", have likewise leaned heavily upon Algren's work.
</item 14>

<item 15>
The Man with the Golden Arm (novel)
The Man with the Golden Arm is a novel by Nelson Algren, published by Doubleday in November 1949.

 One of the seminal novels of post-World War II American letters, "The Man with the Golden Arm" is widely considered Algren's greatest and most enduring work.

 It won the National Book Award in 1950.
</item 15>

<item 16>
Anaïs Nin
Anaïs Nin (] ; born Angela Anaïs Juana Antolina Rosa Edelmira Nin y Culmell; February 21, 1903 – January 14, 1977) was an essayist and memoirist born to Cuban
parents in France, where she was also raised.

 She spent some time in Spain and Cuba, but lived most of her life in the United States, where she became an established author.

 She wrote journals (which span more than 60 years, beginning when she was 11 years old and ending shortly before her death), novels, critical studies, essays,
short stories, and erotica.

 A great deal of her work, including "Delta of Venus" and "Little Birds", was published posthumously.
</item 16>

<item 17>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 17>

<item 18>
Nathanael West
Nathanael West (born Nathan Weinstein; October 17, 1903 – December 22, 1940) was an American author, screenwriter and satirist.
</item 18>

<item 19>
James F. Light
James F. Light was an American literary scholar, university vice president, and provost.

 During his academic career, he helped revive the works of satirist Nathanael West, with the first book length critical study of his work, "Nathanael West: An
Interpretive Study", (Northwestern Univ.

 Press, 1961).

 He was also the leading authority on John William De Forest, the early American realist whose work he critiqued in "John William De Forest" (Twayne Pub.,
1965), and he wrote extensively on J. D. Salinger, Robert Penn Warren and others.
</item 19>

<item 20>
Hotel Kenmore Hall
Hotel Kenmore Hall is a 22-story single room occupancy hotel located at 145 East 23rd Street in the Gramercy section of Manhattan, designed by architect Maurice
Deutsch and constructed in 1927.

 Author Nathanael West lived and worked at the hotel as a night manager in the early years after the hotel opened; one of West's real-life experiences at the
hotel inspired the incident between Romola Martin and Homer Simpson that would later appear in "The Day of the Locust" (1939).

 West allowed friends like Edmund Wilson, Erskine Caldwell, S. J. Perelman and Maxwell Bodenheim free room and meals.

 Dashiell Hammett finished "The Maltese Falcon" here
</item 20>
=== END ITEM id=04649bee63e65a9f ===

=== ITEM id=a705ca378f3e0ed7 ===
Gold sentences and facts:
Sentence 0: Sanitary napkins ( also called sanitary towels or pads ) -- Rectangular pieces of material worn attached to the underwear to absorb menstrual flow , often with an adhesive backing to hold the pad in place . Disposable pads may contain wood pulp or gel products , usually with a plastic lining and bleached . Tampons -- Disposable cylinders of treated rayon / cotton blends or all - cotton fleece , usually bleached , that are inserted into the vagina to absorb menstrual flow . Disposable menstrual cups made of soft plastic -- A firm , flexible cup - shaped device worn inside the vagina to collect menstrual flow .
  Fact 0.0: Sanitary napkins are also called sanitary towels or pads.
  Fact 0.1: Sanitary napkins are rectangular pieces of material worn attached to the underwear to absorb menstrual flow.
  Fact 0.2: Sanitary napkins are often given an adhesive backing to hold the pad in place.
  Fact 0.3: Disposable sanitary pads may contain wood pulp or gel products.
  Fact 0.4: Disposable sanitary pads usually have a plastic lining and are bleached.
  Fact 0.5: Tampons are disposable cylinders of treated rayon / cotton blends or all-cotton fleece.
  Fact 0.6: Tampons are usually bleached.
  Fact 0.7: Tampons are inserted into the vagina to absorb menstrual flow.
  Fact 0.8: Disposable menstrual cups are made of soft plastic.
  Fact 0.9: Disposable menstrual cups are a firm, flexible, cup-shaped device.
  Fact 0.10: Disposable menstrual cups are worn inside the vagina.
  Fact 0.11: Disposable menstrual cups collect menstrual flow.
Sentence 1: Disposable menstrual cups made of soft plastic -- A firm , flexible cup - shaped device worn inside the vagina to collect menstrual flow .
  Fact 1.0: Disposable menstrual cups are made of soft plastic.
  Fact 1.1: Disposable menstrual cups are a firm, flexible, cup-shaped device.
  Fact 1.2: Disposable menstrual cups are worn inside the vagina.
  Fact 1.3: Disposable menstrual cups collect menstrual flow.
Sentence 2: Menstrual cups -- A firm , flexible bell - shaped device worn inside the vagina to collect menstrual flow . Menstrual cups are usually made of silicone and can last 5 years or longer .
  Fact 2.0: Menstrual cups are a firm, flexible, bell-shaped device.
  Fact 2.1: Menstrual cups are worn inside the vagina.
  Fact 2.2: Menstrual cups collect menstrual flow.
  Fact 2.3: Menstrual cups are usually made of silicone.
  Fact 2.4: Menstrual cups can last 5 years or longer.

Retrieved items:
<item 1>
Menstruation
This is in part due to the segregation of male and female peers during educational sessions . Failure to teach an accurate understanding of menstruation to
students of all genders has social implications for gendered relationships and the objectification of women 's bodies . Discomfort arises when students do not
have access to the same information , reinforcing the belief `` that menstruation is gross and should be kept hidden '' . Girls are encouraged to conceal the
fact that they may be menstruating in order to be considered desirable . Sexual harassment and teasing about menstruation cause girls anxiety as they must
struggle to ensure that they give no sign of menstruation . Effective educational programs are essential to providing children and adolescents with clear and
accurate information about menstruation . Several education and sexual health experts have studied the key features necessary for such programs . Some experts
maintain that schools are an appropriate place for menstrual education to take place because they are an institution that young people attend consistently .
Schools are intended to expand students ' knowledge and thus serve as an appropriate site for conveying menstrual education . Other experts argue that programs
led by peers or third - party agencies are more effective than those taught in the school classroom .
</item 1>

<item 2>
Menstruation
Problems with concentration and memory may occur . There may also be depression or anxiety . This is part of premenstrual syndrome ( PMS ) and is estimated to
occur in 20 to 30 % of women . In 3 to 8 % it is severe . More severe symptoms of anxiety or depression may be signs of premenstrual dysphoric disorder ( PMDD )
. Rarely , in individuals who are susceptible , menstruation may be a trigger for menstrual psychosis . Extreme psychological stress can also result in periods
stopping . Bleeding The average volume of menstrual fluid during a monthly menstrual period is 35 milliliters ( 2.4 tablespoons of menstrual fluid ) with 10 --
80 milliliters ( 1 -- 6 tablespoons of menstrual fluid ) considered typical . Menstrual fluid is the correct name for the flow , although many people prefer to
refer to it as menstrual blood . Menstrual fluid contains some blood , as well as cervical mucus , vaginal secretions , and endometrial tissue . Menstrual fluid
is reddish - brown , a slightly darker color than venous blood . About half of menstrual fluid is blood .
</item 2>

<item 3>
Menstruation
Menstrual products ( also called `` feminine hygiene '' products ) are made to absorb or catch menstrual blood . A number of different products are available -
some are disposable , some are reusable . Where women can afford it , items used to absorb or catch menses are usually commercially manufactured products .
Disposable products Disposable sanitary napkin Tampon in plastic applicator Sanitary napkins ( also called sanitary towels or pads ) -- Rectangular pieces of
material worn attached to the underwear to absorb menstrual flow , often with an adhesive backing to hold the pad in place . Disposable pads may contain wood
pulp or gel products , usually with a plastic lining and bleached . Tampons -- Disposable cylinders of treated rayon / cotton blends or all - cotton fleece ,
usually bleached , that are inserted into the vagina to absorb menstrual flow . Disposable menstrual cups made of soft plastic -- A firm , flexible cup - shaped
device worn inside the vagina to collect menstrual flow . Reusable products Menstrual cup Cloth menstrual pad Menstrual cups -- A firm , flexible bell - shaped
device worn inside the vagina to collect menstrual flow . Menstrual cups are usually made of silicone and can last 5 years or longer .
</item 3>

<item 4>
Menstruation
The egg is released from an ovary around day fourteen in the cycle ; the thickened lining of the uterus provides nutrients to an embryo after implantation . If
pregnancy does not occur , the lining is released in what is known as menstruation . Contents ( hide ) 1 Onset and frequency 2 Health effects 2.1 Cramps 2.2
Mood and behavior 2.3 Bleeding 2.4 Menstrual disorders 3 Ovulation suppression 3.1 Birth control 3.2 Breastfeeding 4 Menstrual management 4.1 Disposable
products 4.2 Reusable products 4.3 Non-commercial items 5 Society and culture 5.1 Traditions and taboos 5.1. 1 Islam 5.1. 2 Judaism 5.1. 3 Hinduism 5.1. 4
Christianity 5.1. 5 Secular culture 5.1.
</item 4>

<item 5>
Menstruation
Menstrual cups are usually made of silicone and can last 5 years or longer . Reusable cloth pads -- Pads that are made of cotton ( often organic ) , terrycloth
, or flannel , and may be handsewn ( from material or reused old clothes and towels ) or storebought . Padded panties or period - proof underwear -- Reusable
cloth ( usually cotton ) underwear with extra absorbent layers sewn in to absorb flow . Some also use patented technology to be leak resistant , such as the
brand THINX . Sea sponges -- Natural sponges , worn internally like a tampon to absorb menstrual flow . Blanket , towel -- ( also known as a draw sheet ) --
large reusable piece of cloth , most often used at night , placed between legs to absorb menstrual flow . Non-commercial items In developing countries , many
poor women can not afford commercial feminine hygiene products . Instead , they use materials found in the environment or other improvised materials .
</item 5>

<item 6>
Menstruation
The intention behind this decision was the hope of the inventor , John Rock , to win approval for his invention from the Roman Catholic Church . That attempt
failed , but the 28 - day cycle remained the standard when the pill became available to the public . There is debate among medical researchers about the
potential long - term impacts of these practices upon female health . Some researchers point to the fact that historically , females have had far fewer
menstrual periods throughout their lifetimes , a result of shorter life expectancies , as well as a greater length of time spent pregnant or breast - feeding ,
which reduced the number of periods experienced by females . These researchers believe that the higher number of menstrual periods by females in modern
societies may have a negative impact upon their health . On the other hand , some researchers believe there is a greater potential for negative impacts from
exposing females perhaps unnecessarily to regular low doses of synthetic hormones over their reproductive years . Breastfeeding Main article : Lactational
amenorrhea method Breastfeeding causes negative feedback to occur on pulse secretion of gonadotropin - releasing hormone ( GnRH ) and luteinizing hormone ( LH )
.
</item 6>

<item 7>
Menstruation
Many now argue to describe menstruation in simple terminology , including : Cycle regularity ( irregular , regular , or absent ) Frequency of menstruation (
frequent , normal , or infrequent ) Duration of menstrual flow ( prolonged , normal , or shortened ) Volume of menstrual flow ( heavy , normal , or light )
Dysfunctional uterine bleeding is a hormonally caused bleeding abnormality . Dysfunctional uterine bleeding typically occurs in premenopausal women who do not
ovulate normally ( i.e. are anovulatory ) . All these bleeding abnormalities need medical attention ; they may indicate hormone imbalances , uterine fibroids ,
or other problems . As pregnant women may bleed , a pregnancy test forms part of the evaluation of abnormal bleeding . Women who had undergone female genital
mutilation ( particularly type III - infibulation ) a practice common in parts of Africa , may experience menstrual problems , such as slow and painful
menstruation , that is caused by the near - complete sealing off of the vagina .
</item 7>

<item 8>
Menstruation
Menstruation : A Cultural History . Palgrave Macmillan . ISBN 1 - 4039 - 3935 - 7 . Retrieved 9 November 2013 . Knight , Chris ( 1995 ) . Blood Relations :
Menstruation and the Origins of Culture . New Haven and London : Yale University . ISBN 0 - 300 - 04911 - 0 . Retrieved 9 November 2013 . External links
Wikiquote has quotations related to : Menstruation Wikimedia Commons has media related to Menstruation . Museum of Menstruation Human physiology of sexual
reproduction Menstrual cycle Menarche Menstruation Follicular phase Ovulation Luteal phase Gametogenesis Spermatogenesis ( spermatogonium spermatocyte spermatid
sperm ) Oogenesis ( oogonium oocyte ootid ovum ) Germ cell ( gonocyte gamete ) Human sexual behavior Sexual arousal Sexual intercourse Masturbation Erection
Orgasm Ejaculation Insemination Fertilisation / Fertility Implantation Pregnancy Postpartum period Mechanics of sex Life span Prenatal development / Sexual
dimorphism / Sexual differentiation ( Feminization Virilization
</item 8>

<item 9>
Menstruation
This may be due to the use of small group interactions , the ability of these programs to target specific populations , or the possibility that many teenagers
choose to participate voluntarily in these programs , rather than being mandated to attend school programs . Cost Further information : Tampon tax The cost of
commercial products for menstrual management is considered to be unacceptably high for many women . At least half a million women across the world do not have
enough money to adequately afford these products . This can result in missing school or even dropping out . Known as `` period poverty '' this situation has
resulted in efforts to eliminate taxes on these products . A study by the WHO and UNICEF showed that one out of five women in Scotland have been forced to
improvise with items including toilet paper and old clothes due to the high cost of commercial products . In July 2017 , a pilot program began in Scotland to
have free sanitary products available at schools and food banks for women who can not afford them . Further to this half year pilot program , Scotland 's
opposition Labour Party intends to introduce a bill to make this permanent . Scotland is the first country to ban period poverty .
</item 9>

<item 10>
Menstruation
Menstruation - wikipedia Menstruation Jump to : navigation , search This article is about humans . For other mammals , see Menstruation ( mammal ) . Figure
showing the progression of the menstrual cycle and the different hormones contributing to it . Menstruation , also known as a period or monthly , is the regular
discharge of blood and mucosal tissue ( known as menses ) from the inner lining of the uterus through the vagina . The first period usually begins between
twelve and fifteen years of age , a point in time known as menarche . However , periods may occasionally start as young as eight years old and still be
considered normal . The average age of the first period is generally later in the developing world , and earlier in the developed world . The typical length of
time between the first day of one period and the first day of the next is 21 to 45 days in young women , and 21 to 31 days in adults ( an average of 28 days ) .
Bleeding usually lasts around 2 to 7 days . Menstruation stops occurring after menopause , which usually occurs between 45 and 55 years of age .
</item 10>

<item 11>
Menstruation
Some anthropologists have questioned the energy cost of rebuilding the endometrium every fertility cycle . However , anthropologist Beverly Strassmann has
proposed that the energy savings of not having to continuously maintain the uterine lining more than offsets energy cost of having to rebuild the lining in the
next fertility cycle , even in species such as humans where much of the lining is lost through bleeding ( overt menstruation ) rather than reabsorbed ( covert
menstruation ) . Many have questioned the evolution of overt menstruation in humans and related species , speculating on what advantage there could be to losing
blood associated with dismantling the endometrium , rather than absorbing it , as most mammals do . Humans do , in fact , reabsorb about two - thirds of the
endometrium each cycle . Strassmann asserts that overt menstruation occurs not because it is beneficial in itself . Rather , the fetal development of these
species requires a more developed endometrium , one which is too thick to reabsorb completely . Strassman correlates species that have overt menstruation to
those that have a large uterus relative to the adult female body size .
</item 11>

<item 12>
Menstruation
4 Christianity 5.1. 5 Secular culture 5.1. 6 Other 5.2 Sexual activity 5.3 Education 5.4 Cost 6 Evolution 7 See also 8 References 9 Further reading 10 External
links Onset and frequency Diagram illustrating how the uterus lining builds up and breaks down during the menstrual cycle . The first menstrual period occurs
after the onset of pubertal growth , and is called menarche . The average age of menarche is 12 to 15 . However , it may start as early as eight . The average
age of the first period is generally later in the developing world , and earlier in the developed world . The average age of menarche has changed little in the
United States since the 1950s . Menstruation is the most visible phase of the menstrual cycle and its beginning is used as the marker between cycles . The first
day of menstrual bleeding is the date used for the last menstrual period ( LMP ) .
</item 12>

<item 13>
Menstruation
Instead , they use materials found in the environment or other improvised materials . Absorption materials that may be used by women who can not afford anything
else include : sand , ash , small hole in earth , cloth , whole leaf , leaf fibre ( such as water hyacinth , banana , papyrus , cotton fibre ) , paper ( toilet
paper , re-used newspaper , pulped and dried paper ) , animal pelt e.g. goat skin , double layer of underwear , skirt or sari . Society and culture Amra Padatik
India , celebration of Menstrual Hygiene Day in India Traditions and taboos Main article : Culture and menstruation Further information : Menstrual taboo Many
religions have menstruation - related traditions . Islam Islam prohibits sexual contact with women during menstruation in the 2nd chapter of the Quran . Women
are exempted from Salah ( prayer ) . They are also prohibited from fasting and obligatory fasts of Ramadan are to be performed during other days . During menses
pilgrimages are allowed ; however , circumambulation of the Kaaba is prohibited and is to be performed during other times .
</item 13>

<item 14>
Menstruation
page was last edited on 21 April 2018 , at 12 : 18 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply
. By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a
non-profit organization . About Wikipedia
</item 14>

<item 15>
Menstruation
PMID 8693059 . Jump up ^ Kathleen O'Grady ( 2000 ) . `` Is Menstruation Obsolete ? '' . The Canadian Women 's Health Network . Archived from the original on 13
February 2007 . Retrieved 21 January 2007 . Jump up ^ Desmond Morris ( 1997 ) . `` The Human Sexes '' . Cambridge University Press . Jump up ^ Chris Knight (
1991 ) . Blood relations : menstruation and the origins of culture . New Haven , Conn : Yale University Press . ISBN 0 - 300 - 06308 - 3 . Jump up ^ Adams ,
Cecil ( 20 December 2002 ) . `` Does menstrual synchrony really exist ? '' . The Straight Dope . The Chicago Reader . Archived from the original on 15 September
2008 . Retrieved 10 January 2007 . Further reading Howie , Gillian ; Shail , Andrew ( 2005 ) . Menstruation : A Cultural History . Palgrave Macmillan .
</item 15>

<item 16>
Menstruation
- K. , 2010 . An Anthropology of Biomedicine . Oxford : Wiley - Blackwell . Jump up ^ Sushil Sharma , `` Women hail menstruation ruling '' Archived 31 August
2010 at the Wayback Machine. , BBC News , 15 September 2005 . Jump up ^ Ann Intern Med. 1982 Jun ; 96 ( 6 Pt 2 ) : 921 -- 3 . `` Vaginal physiology during
menstruation . '' Jump up ^ Oettel , Michael ; Schillinger , Ekkehard ( 6 December 2012 ) . Estrogens and Antiestrogens II : Pharmacology and Clinical
Application of Estrogens and Antiestrogen . Springer Science & Business Media . p. 355 . ISBN 9783642601071 . Archived from the original on 16 January 2017 .
Jump up ^ Sooki , Zahra ; Shariati , Mohammad ; Chaman , Reza ; Khosravi , Ahmad ; Effatpanah , Mohammad ; Keramat , Afsaneh ( 2016 - 02 - 20 ) .
</item 16>

<item 17>
Menstruation
Scotland is the first country to ban period poverty . In 2015 a petition was put forward in England seeking the elimination of the 5 % `` tampon tax '' . The
government voted in favour but it has yet to be implemented due to Brexit complications . In England , one in ten women between 14 and 21 can not afford
menstrual management products . In the United States , nine states have eliminated the tampon tax , and seven states have introduced legislation . In January
2018 , California rejected a proposal to eliminate tampon tax . Evolution All female placental mammals have a uterine lining that builds up when the animal is
fertile , but it is dismantled when the animal is infertile . Most female mammals have an estrous cycle , yet only primates ( including humans ) , several
species of bats , and elephant shrews have a menstrual cycle . ( Killer whales , Orcinus orca , are one of the few species to experience menopause . ) Some
anthropologists have questioned the energy cost of rebuilding the endometrium every fertility cycle .
</item 17>

<item 18>
Menstruation
ISSN 0022 - 4499 . PMID 12476253 . Jump up ^ https://www.msn.com/en-us/news/us/could-this-be-the-first-country-to-end-period-poverty/ar-AAw1fu4 Jump up ^
http://www.bbc.com/news/av/uk-england-hampshire-43148080/period-poverty-helping-homeless-and-vulnerable-women Jump up ^
https://www.usatoday.com/story/news/world/2018/04/18/scotland-end-period-poverty-tampon-tax/502020002/ Jump up ^ `` Why do women menstruate ? '' . ScienceBlogs.
2011 . Archived from the original on 27 January 2013 . Retrieved 15 January 2013 . ^ Jump up to : Strassmann BI ( 1996 ) . `` The evolution of endometrial
cycles and menstruation '' . The Quarterly Review of Biology . 71 ( 2 ) : 181 -- 220 . doi : 10.1086 / 419369 . PMID 8693059 .
</item 18>

<item 19>
Menstruation
Vaginal pH is higher and thus less acidic than normal , the cervix is lower in its position , the cervical opening is more dilated , and the uterine endometrial
lining is absent , thus allowing organisms direct access to the bloodstream through the numerous blood vessels that nourish the uterus . All these conditions
increase the chance of infection during menstruation . Education Menstruation education is frequently taught in combination with sex education in the US ,
although one study suggests that girls would prefer their mothers to be the primary source of information about menstruation and puberty . A Nigerian study
showed the following breakdown in menstruation education : `` parents of 56.1 % , friends of 53.18 % , books of 45.56 % , teachers of 44.15 % , internet of
45.19 % , and health centers of 54.14 % '' held the most influence in terms of menstruation education . Information about menstruation is often shared among
friends and peers , which may promote a more positive outlook on puberty . The quality of menstrual education in a society determines the accuracy of people 's
understanding of the process .
</item 19>

<item 20>
Graph query row:
entity: Menstrual cup
relationship: PART_OF
related: Reusable products
</item 20>
=== END ITEM id=a705ca378f3e0ed7 ===

=== ITEM id=1bdcaef12a941ed9 ===
Gold sentences and facts:
Sentence 0: Dual - Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) Age of Child Housing Food Transport . Clothing Health Child Care / Education Misc . Total Before - tax income : Less than $59,410 ( Average = $38,000 ) 0 to 2 2,990 1,160 1,170 640 630 2,040 420 9,050 3 to 5 2,990 1,260 1,230 500 590 1,910 620 9,100 6 to 8 2,990 1,710 1,350 570 660 1,290 630 8,760 9 to 11 2,990 1,970 1,350 580 710 1,910 630 9,520 12 to 14 2,990 2,130 1,480 690 1,090 1,110 700 9,960 15 to 17 2,990 2,120 1,630 730 1,010 1,290 580 9,970 Total 53,820 31,050 24,630 11,130 14,070 23,640 10,740 169,080 Before - tax income : $59,410 to $102,870 ( Average = $79,940 ) 0 to 2 3,920 1,405 1,690 760 850 2,860 890 12,370 3 to 5 3,920 1,490 1,740 610 800 2,740 1,090 12,390 6 to 8 3,920 2,100 1,860 680 940 1,680 1,110 12,290 9 to 11 3,920 2,400 1,870 710 1,000 2,110 1,100 13,110 12 to 14 3,920 2,580 1,990 840 1,410 1,910 1,170 13,820 15 to 17 3,920 2,570 2,150 900 1,330 2,400 1,050 14,320 Total 70,560 37,620 33,900 13,500 18,990 41,100 19,230 234,900 Before - tax income : More than $102,870 ( Average = $180,040 ) 0 to 2 7,100 1,900 2,550 1,050 980 5,090 1,790 20,460 3 to 5 7,100 2,000 2,610 880 930 4,970 1,990 20,480 6 to 8 7,100 2,630 2,730 970 1,080 3,910 2,000 20,420 9 to 11 7,100 2,980 2,730 1,010 1,150 4,350 2,000 21,320 12 to 14 7,100 3,190 2,860 1,170 1,610 4,700 2,070 22,700 15 to 17 7,100 3,180 3,020 1,280 1,520 6,460 1,950 24,510 Total 127,800 47,640 49,500 19,080 21,810 88,440 35,400 389,670
  Fact 0.0: The table gives USDA average spending per child for dual-parent families, not the basic cost of raising a child
  Fact 0.1: Spending categories are housing, food, transport, clothing, health, child care and education, miscellaneous, and total
  Fact 0.2: Dual-parent families with before-tax income under $59,410 have an average before-tax income of $38,000
  Fact 0.3: Dual-parent families with before-tax income under $59,410 and a child aged 0 to 2 spend $2,990 on housing, $1,160 on food, $1,170 on transport, $640 on clothing, $630 on health, $2,040 on child care and education, $420 on miscellaneous, totaling $9,050
  Fact 0.4: Dual-parent families with before-tax income under $59,410 and a child aged 3 to 5 spend $2,990 on housing, $1,260 on food, $1,230 on transport, $500 on clothing, $590 on health, $1,910 on child care and education, $620 on miscellaneous, totaling $9,100
  Fact 0.5: Dual-parent families with before-tax income under $59,410 and a child aged 6 to 8 spend $2,990 on housing, $1,710 on food, $1,350 on transport, $570 on clothing, $660 on health, $1,290 on child care and education, $630 on miscellaneous, totaling $8,760
  Fact 0.6: Dual-parent families with before-tax income under $59,410 and a child aged 9 to 11 spend $2,990 on housing, $1,970 on food, $1,350 on transport, $580 on clothing, $710 on health, $1,910 on child care and education, $630 on miscellaneous, totaling $9,520
  Fact 0.7: Dual-parent families with before-tax income under $59,410 and a child aged 12 to 14 spend $2,990 on housing, $2,130 on food, $1,480 on transport, $690 on clothing, $1,090 on health, $1,110 on child care and education, $700 on miscellaneous, totaling $9,960
  Fact 0.8: Dual-parent families with before-tax income under $59,410 and a child aged 15 to 17 spend $2,990 on housing, $2,120 on food, $1,630 on transport, $730 on clothing, $1,010 on health, $1,290 on child care and education, $580 on miscellaneous, totaling $9,970
  Fact 0.9: Dual-parent families with before-tax income under $59,410 have totals across all age groups of $53,820 housing, $31,050 food, $24,630 transport, $11,130 clothing, $14,070 health, $23,640 child care and education, $10,740 miscellaneous, and $169,080 overall
  Fact 0.10: Dual-parent families with before-tax income of $59,410 to $102,870 have an average before-tax income of $79,940
  Fact 0.11: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 0 to 2 spend $3,920 on housing, $1,405 on food, $1,690 on transport, $760 on clothing, $850 on health, $2,860 on child care and education, $890 on miscellaneous, totaling $12,370
  Fact 0.12: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 3 to 5 spend $3,920 on housing, $1,490 on food, $1,740 on transport, $610 on clothing, $800 on health, $2,740 on child care and education, $1,090 on miscellaneous, totaling $12,390
  Fact 0.13: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 6 to 8 spend $3,920 on housing, $2,100 on food, $1,860 on transport, $680 on clothing, $940 on health, $1,680 on child care and education, $1,110 on miscellaneous, totaling $12,290
  Fact 0.14: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 9 to 11 spend $3,920 on housing, $2,400 on food, $1,870 on transport, $710 on clothing, $1,000 on health, $2,110 on child care and education, $1,100 on miscellaneous, totaling $13,110
  Fact 0.15: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 12 to 14 spend $3,920 on housing, $2,580 on food, $1,990 on transport, $840 on clothing, $1,410 on health, $1,910 on child care and education, $1,170 on miscellaneous, totaling $13,820
  Fact 0.16: Dual-parent families with before-tax income of $59,410 to $102,870 and a child aged 15 to 17 spend $3,920 on housing, $2,570 on food, $2,150 on transport, $900 on clothing, $1,330 on health, $2,400 on child care and education, $1,050 on miscellaneous, totaling $14,320
  Fact 0.17: Dual-parent families with before-tax income of $59,410 to $102,870 have totals across all age groups of $70,560 housing, $37,620 food, $33,900 transport, $13,500 clothing, $18,990 health, $41,100 child care and education, $19,230 miscellaneous, and $234,900 overall
  Fact 0.18: Dual-parent families with before-tax income over $102,870 have an average before-tax income of $180,040
  Fact 0.19: Dual-parent families with before-tax income over $102,870 and a child aged 0 to 2 spend $7,100 on housing, $1,900 on food, $2,550 on transport, $1,050 on clothing, $980 on health, $5,090 on child care and education, $1,790 on miscellaneous, totaling $20,460
  Fact 0.20: Dual-parent families with before-tax income over $102,870 and a child aged 3 to 5 spend $7,100 on housing, $2,000 on food, $2,610 on transport, $880 on clothing, $930 on health, $4,970 on child care and education, $1,990 on miscellaneous, totaling $20,480
  Fact 0.21: Dual-parent families with before-tax income over $102,870 and a child aged 6 to 8 spend $7,100 on housing, $2,630 on food, $2,730 on transport, $970 on clothing, $1,080 on health, $3,910 on child care and education, $2,000 on miscellaneous, totaling $20,420
  Fact 0.22: Dual-parent families with before-tax income over $102,870 and a child aged 9 to 11 spend $7,100 on housing, $2,980 on food, $2,730 on transport, $1,010 on clothing, $1,150 on health, $4,350 on child care and education, $2,000 on miscellaneous, totaling $21,320
  Fact 0.23: Dual-parent families with before-tax income over $102,870 and a child aged 12 to 14 spend $7,100 on housing, $3,190 on food, $2,860 on transport, $1,170 on clothing, $1,610 on health, $4,700 on child care and education, $2,070 on miscellaneous, totaling $22,700
  Fact 0.24: Dual-parent families with before-tax income over $102,870 and a child aged 15 to 17 spend $7,100 on housing, $3,180 on food, $3,020 on transport, $1,280 on clothing, $1,520 on health, $6,460 on child care and education, $1,950 on miscellaneous, totaling $24,510
  Fact 0.25: Dual-parent families with before-tax income over $102,870 have totals across all age groups of $127,800 housing, $47,640 food, $49,500 transport, $19,080 clothing, $21,810 health, $88,440 child care and education, $35,400 miscellaneous, and $389,670 overall

Retrieved items:
<item 1>
Cost of raising a child
440 15 to 17 2,840 2,270 1,130 460 930 880 670 9,180 Total 51,120 33,090 17,850 7,080 12,840 22,980 12,450 157,410 Before - tax income : $59,410 or more (
Average = $107,820 ) 0 to 2 5,880 2,080 1,920 590 980 3,670 1,650 16,770 3 to 5 5,880 2,070 2,160 500 1,090 4,210 1,750 17,660 6 to 8 5,880 2,680 2,260 530
1,180 3,350 1,930 17,810 9 to 11 5,880 3,000 2,300 610 1,110 3,880 1,880 18,660 12 to 14 5,880 3,080 2,370 650 1,560 4,
</item 1>

<item 2>
Cost of raising a child
Results have been weighted to nationally representative criteria United States ( edit ) The tax exemption per child is $3,900 in 2013 which is based on the
basic cost of raising a child . Plus there is a tax credit up to $1000 for each child. citation needed Based on a survey by the U.S. Department of Agriculture ,
the table below shows the estimated Average Spending on Children by Families . The data comes from the Consumer Expenditure Survey by the U.S. Department of
Labor , conducted from 2005 - 06 . The figures have been updated to 2011 dollars using the Consumer Price Index . However , some dispute the numbers as being
biased high for political reasons ( e.g. , Texas A&M University Finance Professor H. Swint Friday : `` The numbers , reported by the U.S. Department of
Agriculture , are outrageously misleading . Often government statistics are produced for political objectives that cause the research methodology to be biased
toward finding the highest dollar amount to support the objective . '' ) . These figures from the USDA go up to age 18 , and do not include any college or
university education .
</item 2>

<item 3>
Cost of raising a child
480 6 to 8 7,100 2,630 2,730 970 1,080 3,910 2,000 20,420 9 to 11 7,100 2,980 2,730 1,010 1,150 4,350 2,000 21,320 12 to 14 7,100 3,190 2,860 1,170 1,610 4,700
2,070 22,700 15 to 17 7,100 3,180 3,020 1,280 1,520 6,460 1,950 24,510 Total 127,800 47,640 49,500 19,080 21,810 88,440 35,400 389,670 All numbers are in US
dollars . Also notice that the dual parent and solo parent charts use different income ranges so that direct comparison between the two should be undertaken
with care .
</item 3>

<item 4>
Cost of raising a child
880 3,080 2,370 650 1,560 4,150 1,980 19,670 15 to 17 5,880 3,220 2,370 730 1,550 5,010 1,810 20,570 Total 105,840 48,390 40,140 10,830 22,410 72,810 33,000
333,420 All numbers are in US dollars . India ( edit ) Based on an estimate by Economic Times in April 2011 , the cost of raising a child from birth to age of
majority ( 21 Years ) for a middle to upper - middle income family comes to about ₹ 55 lakh ( US $87,000 ) in total . Cost break up is as follows : Cost of
raising a child in India ( as of April , 2011 ) Expenditure Class Estimated Cost ( Rs .
</item 4>

<item 5>
Cost of raising a child
110 12,290 9 to 11 3,920 2,400 1,870 710 1,000 2,110 1,100 13,110 12 to 14 3,920 2,580 1,990 840 1,410 1,910 1,170 13,820 15 to 17 3,920 2,570 2,150 900 1,330
2,400 1,050 14,320 Total 70,560 37,620 33,900 13,500 18,990 41,100 19,230 234,900 Before - tax income : More than $102,870 ( Average = $180,040 ) 0 to 2 7,100
1,900 2,550 1,050 980 5,090 1,790 20,460 3 to 5 7,100 2,000 2,610 880 930 4,970 1,990 20,480 6 to 8 7,100 2,630 2,
</item 5>

<item 6>
Cost of raising a child
970 1,350 580 710 1,910 630 9,520 12 to 14 2,990 2,130 1,480 690 1,090 1,110 700 9,960 15 to 17 2,990 2,120 1,630 730 1,010 1,290 580 9,970 Total 53,820 31,050
24,630 11,130 14,070 23,640 10,740 169,080 Before - tax income : $59,410 to $102,870 ( Average = $79,940 ) 0 to 2 3,920 1,405 1,690 760 850 2,860 890 12,370 3
to 5 3,920 1,490 1,740 610 800 2,740 1,090 12,390 6 to 8 3,920 2,100 1,860 680 940 1,680 1,110 12,290 9 to 11 3,920 2,
</item 6>

<item 7>
Cost of raising a child
- from Reuters , retrieved August 5 , 2012 . `` Cost of raising children not as high as government would have you believe '' - from caller.com , retrieved March
31 , 2013 . `` Cost of Raising Children in the US '' - from Globe Life Insurance , retrieved September 11 ,
</item 7>

<item 8>
Cost of raising a child
www.lv.com . Retrieved 2016 - 06 - 27 . Jump up ^ Friday , H. Swint ( July 20 , 2007 ) . `` Cost of raising children not as high as government would have you
believe '' . caller.com . Retrieved March 31 , 2013 . Jump up ^ http://abcnews.go.com/Business/page?id=4019746 ^ Jump up to : Lino , Mark . `` Expenditures on
Children by Families , 2011 ( Miscellaneous Publication Number 1528 - 2011 ) '' ( PDF ) . United States Department of Agriculture , Center for Nutrition Policy
and Promotion . Retrieved August 5 , 2012 . Jump up ^ `` How much it cost to raise a child '' ( pdf ) . report . Economic Times . 18 April 2011 . Retrieved 13
July 2016 . External links ( edit ) `` Raising that ' 07 baby will cost $204,060 in U.S. '' - from Reuters , retrieved August 5 , 2012 .
</item 8>

<item 9>
Cost of raising a child
Cost of raising a child - wikipedia Cost of raising a child Jump to : navigation , search The cost of raising a child varies from country to country . The cost
of raising a child is usually determined according to a formula that accounts for major areas of expenditure , such as food , housing , and clothing . However ,
any given family 's actual expenses may differ from the estimates . For example , the rent on a home does not usually change when the tenants have another child
, so the family 's housing costs may remain the same . In other cases , the home may be too small , in which case the family might move to a larger home at a
higher cost . Contents ( hide ) 1 Developing countries 2 United Kingdom 3 United States 3.1 Dual - Parent Family - USDA Average Spending per Child ( not the
basic cost of raising ) 3.2 Single - Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) 4 India 5 See also 6 References 7
External links Developing countries ( edit ) According to Globalissues.org , `` Almost half the world -- over three billion people -- live on less than $2.50 a
day . ''
</item 9>

<item 10>
Cost of raising a child
Single - Parent Family - USDA Average Spending per Child ( not the basic cost of raising ) ( edit ) Single - Parent Family - USDA Average Spending per Child (
not the basic cost of raising ) Age of Child Housing Food Transport . Clothing Health Child care / Education Misc . Total Before - tax income : Less than
$40,410 ( Average = $18,350 ) 0 to 2 2,840 1,400 680 410 520 1,400 510 7,760 3 to 5 2,840 1,370 920 330 600 1,940 610 8,610 6 to 8 2,840 1,830 1,030 340 670
1,940 780 8,450 9 to 11 2,840 2,010 1,060 400 620 1,360 740 9,030 12 to 14 2,840 2,150 1,130 420 940 1,120 840 9,440 15 to 17 2,840 2,270 1,
</item 10>
=== END ITEM id=1bdcaef12a941ed9 ===

=== ITEM id=b58794f26939ea68 ===
Gold sentences and facts:
Sentence 0: Brain tissue consumes a large amount of energy in proportion to its volume , so large brains place severe metabolic demands on animals . The need to limit body weight in order , for example , to fly , has apparently led to selection for a reduction of brain size in some species , such as bats . Most of the brain 's energy consumption goes into sustaining the electric charge ( membrane potential ) of neurons . Most vertebrate species devote between 2 % and 8 % of basal metabolism to the brain . In primates , however , the percentage is much higher -- in humans it rises to 20 -- 25 % . The energy consumption of the brain does not vary greatly over time , but active regions of the cerebral cortex consume somewhat more energy than inactive regions ; this forms the basis for the functional brain imaging methods PET , fMRI , and NIRS . The brain typically gets most of its energy from oxygen - dependent metabolism of glucose ( i.e. , blood sugar ) , but ketones provide a major alternative source , together with contributions from medium chain fatty acids ( caprylic and heptanoic acids ) , lactate , acetate , and possibly amino acids .
  Fact 0.0: Brain tissue consumes a large amount of energy in proportion to its volume.
  Fact 0.1: Large brains place severe metabolic demands on animals.
  Fact 0.2: The need to limit body weight, for example in order to fly, has apparently led to selection for a reduction of brain size in some species.
  Fact 0.3: Bats are one of the species that have apparently been selected for reduced brain size.
  Fact 0.4: Most of the brain's energy consumption goes into sustaining the electric charge (membrane potential) of neurons.
  Fact 0.5: Most vertebrate species devote between 2% and 8% of basal metabolism to the brain.
  Fact 0.6: In primates, the percentage of basal metabolism devoted to the brain is much higher.
  Fact 0.7: In humans, the brain's share of basal metabolism rises to 20-25%.
  Fact 0.8: The energy consumption of the brain does not vary greatly over time.
  Fact 0.9: Active regions of the cerebral cortex consume somewhat more energy than inactive regions.
  Fact 0.10: This difference in energy use forms the basis for the functional brain imaging methods PET, fMRI, and NIRS.
  Fact 0.11: The brain typically gets most of its energy from oxygen-dependent metabolism of glucose (blood sugar).
  Fact 0.12: Ketones provide a major alternative energy source for the brain.
  Fact 0.13: Medium chain fatty acids (caprylic and heptanoic acids), lactate, acetate, and possibly amino acids also contribute to the brain's energy supply.

Retrieved items:
<item 1>
Brain
Hum Brain Mapp. 16 ( 1 ) : 14 -- 23 . doi : 10.1002 / hbm. 10026 . PMID 11870923 . Jump up ^ Ebert , D. ; Haller , RG. ; Walton , ME . ( Jul 2003 ) . `` Energy
contribution of octanoate to intact rat brain metabolism measured by 13C nuclear magnetic resonance spectroscopy '' . J Neurosci. 23 ( 13 ) : 5928 -- 35 . PMID
12843297 . Jump up ^ Marin - Valencia , I. ; Good , LB. ; Ma , Q. ; Malloy , CR. ; Pascual , JM . ( Feb 2013 ) . `` Heptanoate as a neural fuel : energetic and
neurotransmitter precursors in normal and glucose transporter I - deficient ( G1D ) brain '' . J Cereb Blood Flow Metab. 33 ( 2 ) : 175 -- 82 . doi : 10.1038 /
jcbfm. 2012.151 . PMC 3564188 .
</item 1>

<item 2>
Brain
In rituals Some archaeological evidence suggests that the mourning rituals of European Neanderthals also involved the consumption of the brain . The Fore people
of Papua New Guinea are known to eat human brains . In funerary rituals , those close to the dead would eat the brain of the deceased to create a sense of
immortality . A prion disease called kuru has been traced to this . For Tanning The brain can be useful to hunters : most animals have enough brain matter for
use in the tanning of their own hides . See also Brain -- computer interface Central nervous system disease List of neuroscience databases Neurological disorder
Neuroplasticity Optogenetics Outline of neuroscience References Jump up ^ Pelvig , DP ; Pakkenberg , H ; Stark , AK ; Pakkenberg , B ( 2008 ) . `` Neocortical
glial cell numbers in human brains '' . Neurobiology of Aging. 29 ( 11 ) : 1754 -- 1762 . doi : 10.1016 / j. neurobiolaging. 2007.04. 013 . PMID 17544173 . Jump
up ^ Yuste , Rafael ; Church , George M.
</item 2>

<item 3>
Brain
Physiologically , the function of the brain is to exert centralized control over the other organs of the body . The brain acts on the rest of the body both by
generating patterns of muscle activity and by driving the secretion of chemicals called hormones . This centralized control allows rapid and coordinated
responses to changes in the environment . Some basic types of responsiveness such as reflexes can be mediated by the spinal cord or peripheral ganglia , but
sophisticated purposeful control of behavior based on complex sensory input requires the information integrating capabilities of a centralized brain . The
operations of individual brain cells are now understood in considerable detail but the way they cooperate in ensembles of millions is yet to be solved . Recent
models in modern neuroscience treat the brain as a biological computer , very different in mechanism from an electronic computer , but similar in the sense that
it acquires information from the surrounding world , stores it , and processes it in a variety of ways . This article compares the properties of brains across
the entire range of animal species , with the greatest attention to vertebrates . It deals with the human brain insofar as it shares the properties of other
brains . The ways in which the human brain differs from other brains are covered in the human brain article .
</item 3>

<item 4>
Brain
`` Acetate transport and utilization in the rat brain '' . J Neurochem. 109 Suppl 1 ( Suppl 1 ) : 46 -- 54 . doi : 10.1111 / j. 1471 - 4159.2009. 05895. x . PMC
2722917 . PMID 19393008 . Jump up ^ Soengas , JL ; Aldegunde , M ( 2002 ) . `` Energy metabolism of fish brain '' . Comparative Biochemistry and Physiology B.
131 ( 3 ) : 271 -- 296 . doi : 10.1016 / S1096 - 4959 ( 02 ) 00022 - 2 . PMID 11959012 . ^ Jump up to : Carew , TJ ( 2000 ) . `` Ch. 1 '' . Behavioral
Neurobiology : the Cellular Organization of Natural Behavior . Sinauer Associates . ISBN 978 - 0 - 87893 - 092 - 0 . Jump up ^ Dafny , N. `` Anatomy of the
spinal cord '' .
</item 4>

<item 5>
Brain
PMID 7282965 . Jump up ^ Raichle , M ; Gusnard , DA ( 2002 ) . `` Appraising the brain 's energy budget '' . Proc. Natl. Acad. Sci. U.S.A. 99 ( 16 ) : 10237 --
10239 . Bibcode : 2002PNAS ... 9910237R . doi : 10.1073 / pnas. 172399499 . PMC 124895 . PMID 12149485 . Jump up ^ Mehagnoul - Schipper , DJ ; Van Der Kallen ,
BF ; Colier , WNJM ; Van Der Sluijs , MC ; Van Erning , LJ ; Thijssen , HO ; Oeseburg , B ; Hoefnagels , WH ; Jansen , RW ( 2002 ) . `` Simultaneous
measurements of cerebral oxygenation changes during brain activation by near - infrared spectroscopy and functional magnetic resonance imaging in healthy young
and elderly subjects '' . Hum Brain Mapp. 16 ( 1 ) : 14 -- 23 .
</item 5>

<item 6>
Brain
The retina , before birth , contains special mechanisms that cause it to generate waves of activity that originate spontaneously at a random point and then
propagate slowly across the retinal layer . These waves are useful because they cause neighboring neurons to be active at the same time ; that is , they produce
a neural activity pattern that contains information about the spatial arrangement of the neurons . This information is exploited in the midbrain by a mechanism
that causes synapses to weaken , and eventually vanish , if activity in an axon is not followed by activity of the target cell . The result of this
sophisticated process is a gradual tuning and tightening of the map , leaving it finally in its precise adult form . Similar things happen in other brain areas
: an initial synaptic matrix is generated as a result of genetically determined chemical guidance , but then gradually refined by activity - dependent
mechanisms , partly driven by internal dynamics , partly by external sensory inputs . In some cases , as with the retina - midbrain system , activity patterns
depend on mechanisms that operate only in the developing brain , and apparently exist solely to guide development . In humans and many other mammals , new
neurons are created mainly before birth , and the infant brain contains substantially more neurons than the adult brain .
</item 6>

<item 7>
Brain
Another approach to brain function is to examine the consequences of damage to specific brain areas . Even though it is protected by the skull and meninges ,
surrounded by cerebrospinal fluid , and isolated from the bloodstream by the blood -- brain barrier , the delicate nature of the brain makes it vulnerable to
numerous diseases and several types of damage . In humans , the effects of strokes and other types of brain damage have been a key source of information about
brain function . Because there is no ability to experimentally control the nature of the damage , however , this information is often difficult to interpret .
In animal studies , most commonly involving rats , it is possible to use electrodes or locally injected chemicals to produce precise patterns of damage and then
examine the consequences for behavior . Computational neuroscience encompasses two approaches : first , the use of computers to study the brain ; second , the
study of how brains perform computation . On one hand , it is possible to write a computer program to simulate the operation of a group of neurons by making use
of systems of equations that describe their electrochemical activity ; such simulations are known as biologically realistic neural networks .
</item 7>

<item 8>
Brain
2012.151 . PMC 3564188 . PMID 23072752 . Jump up ^ Boumezbeur , F. ; Petersen , KF. ; Cline , GW. ; Mason , GF. ; Behar , KL. ; Shulman , GI. ; Rothman , DL. (
Oct 2010 ) . `` The contribution of blood lactate to brain energy metabolism in humans measured by dynamic 13C nuclear magnetic resonance spectroscopy '' . J
Neurosci. 30 ( 42 ) : 13983 -- 91 . doi : 10.1523 / JNEUROSCI. 2040 - 10.2010 . PMC 2996729 . PMID 20962220 . Jump up ^ Deelchand , DK. ; Shestov , AA. ; Koski
, DM. ; Uğurbil , K. ; Henry , PG . ( May 2009 ) . `` Acetate transport and utilization in the rat brain '' . J Neurochem.
</item 8>

<item 9>
Brain
In mammals , the cerebral cortex tends to show large slow delta waves during sleep , faster alpha waves when the animal is awake but inattentive , and chaotic -
looking irregular activity when the animal is actively engaged in a task . During an epileptic seizure , the brain 's inhibitory control mechanisms fail to
function and electrical activity rises to pathological levels , producing EEG traces that show large wave and spike patterns not seen in a healthy brain .
Relating these population - level patterns to the computational functions of individual neurons is a major focus of current research in neurophysiology .
Metabolism All vertebrates have a blood -- brain barrier that allows metabolism inside the brain to operate differently from metabolism in other parts of the
body . Glial cells play a major role in brain metabolism by controlling the chemical composition of the fluid that surrounds neurons , including levels of ions
and nutrients . Brain tissue consumes a large amount of energy in proportion to its volume , so large brains place severe metabolic demands on animals . The
need to limit body weight in order , for example , to fly , has apparently led to selection for a reduction of brain size in some species , such as bats .
</item 9>

<item 10>
Brain
Some aspects of brain structure are common to almost the entire range of animal species ; others distinguish `` advanced '' brains from more primitive ones , or
distinguish vertebrates from invertebrates . The simplest way to gain information about brain anatomy is by visual inspection , but many more sophisticated
techniques have been developed . Brain tissue in its natural state is too soft to work with , but it can be hardened by immersion in alcohol or other fixatives
, and then sliced apart for examination of the interior . Visually , the interior of the brain consists of areas of so - called grey matter , with a dark color
, separated by areas of white matter , with a lighter color . Further information can be gained by staining slices of brain tissue with a variety of chemicals
that bring out areas where specific types of molecules are present in high concentrations . It is also possible to examine the microstructure of brain tissue
using a microscope , and to trace the pattern of connections from one brain area to another . Cellular structure Neurons generate electrical signals that travel
along their axons . When a pulse of electricity reaches a junction called a synapse , it causes a neurotransmitter chemical to be released , which binds to
receptors on other cells and thereby alters their electrical activity .
</item 10>

<item 11>
Cellular respiration
Double / Multiple Sugars & Glycans Simple Sugars Inositol - P Amino Sugars & Sialic Acids Nucleotide Sugars Hexose - P Triose - P Glycerol P - glycerates
Pentose - P Tetrose - P Propionyl - CoA Succinate Acetyl - CoA Pentose - P P - glycerates Glyoxylate Photosystems Pyruvate Lactate Acetyl - CoA Citrate Oxalo -
acetate Malate Succinyl - CoA α - Keto - glutarate Ketone Bodies Respiratory Chain Serine Group Alanine Branched - chain Amino Acids Aspartate Group Homoserine
Group & Lysine Glutamate Group & Proline Arginine Creatine & Polyamines Ketogenic & Glucogenic Amino Acids Amino Acids Shikimate Aromatic Amino Acids &
Histidine Ascorbate ( Vitamin C ) δ - ALA Bile Pigments Hemes Cobalamins ( Vitamin B ) Various Vitamin B 's Calciferols ( Vitamin D ) Retinoids ( Vitamin A )
Quinones ( Vitamin K ) & Carotenoids ( Vitamin E ) Cofactors
</item 11>

<item 12>
Brain
These studies complemented the anatomical picture with a conception of the brain as a dynamic entity . Reflecting the new understanding , in 1942 Charles
Sherrington visualized the workings of the brain waking from sleep : The great topmost sheet of the mass , that where hardly a light had twinkled or moved ,
becomes now a sparkling field of rhythmic flashing points with trains of traveling sparks hurrying hither and thither . The brain is waking and with it the mind
is returning . It is as if the Milky Way entered upon some cosmic dance . Swiftly the head mass becomes an enchanted loom where millions of flashing shuttles
weave a dissolving pattern , always a meaningful pattern though never an abiding one ; a shifting harmony of subpatterns . -- Sherrington , 1942 , Man on his
Nature The invention of electronic computers in the 1940s , along with the development of mathematical information theory , led to a realization that brains can
potentially be understood as information processing systems . This concept formed the basis of the field of cybernetics , and eventually gave rise to the field
now known as computational neuroscience .
</item 12>

<item 13>
Photosynthesis
- P Tetrose - P Propionyl - CoA Succinate Acetyl - CoA Pentose - P P - glycerates Glyoxylate Photosystems Pyruvate Lactate Acetyl - CoA Citrate Oxalo - acetate
Malate Succinyl - CoA α - Keto - glutarate Ketone Bodies Respiratory Chain Serine Group Alanine Branched - chain Amino Acids Aspartate Group Homoserine Group &
Lysine Glutamate Group & Proline Arginine Creatine & Polyamines Ketogenic & Glucogenic Amino Acids Amino Acids Shikimate Aromatic Amino Acids & Histidine
Ascorbate ( Vitamin C ) δ - ALA Bile Pigments Hemes Cobalamins ( Vitamin B ) Various Vitamin B 's Calciferols ( Vitamin D ) Retinoids ( Vitamin A ) Quinones (
Vitamin K ) & Carotenoids ( Vitamin E ) Cofactors Vitamins & Minerals Antioxidants PRPP Nucleotides Nucleic Acids Proteins Glycoproteins & Proteoglycans
Chlorophylls MEP MVA Acetyl - CoA Polyketides Terpenoid Backbones
</item 13>

<item 14>
Brain
Several hypothalamic nuclei receive input from sensors located in the lining of blood vessels , conveying information about temperature , sodium level , glucose
level , blood oxygen level , and other parameters . These hypothalamic nuclei send output signals to motor areas that can generate actions to rectify
deficiencies . Some of the outputs also go to the pituitary gland , a tiny gland attached to the brain directly underneath the hypothalamus . The pituitary
gland secretes hormones into the bloodstream , where they circulate throughout the body and induce changes in cellular activity . Motivation Components of the
basal ganglia , shown in two cross-sections of the human brain . Blue : caudate nucleus and putamen . Green : globus pallidus . Red : subthalamic nucleus .
Black : substantia nigra . The individual animals need to express survival - promoting behaviors , such as seeking food , water , shelter , and a mate . The
motivational system in the brain monitors the current state of satisfaction of these goals , and activates behaviors to meet any needs that arise . The
motivational system works largely by a reward -- punishment mechanism .
</item 14>

<item 15>
Brain
Vertebrate brains are surrounded by a system of connective tissue membranes called meninges that separate the skull from the brain . Blood vessels enter the
central nervous system through holes in the meningeal layers . The cells in the blood vessel walls are joined tightly to one another , forming the blood --
brain barrier , which blocks the passage of many toxins and pathogens ( though at the same time blocking antibodies and some drugs , thereby presenting special
challenges in treatment of diseases of the brain ) . Neuroanatomists usually divide the vertebrate brain into six main regions : the telencephalon ( cerebral
hemispheres ) , diencephalon ( thalamus and hypothalamus ) , mesencephalon ( midbrain ) , cerebellum , pons , and medulla oblongata . Each of these areas has a
complex internal structure . Some parts , such as the cerebral cortex and the cerebellar cortex , consist of layers that are folded or convoluted to fit within
the available space . Other parts , such as the thalamus and hypothalamus , consist of clusters of many small nuclei .
</item 15>

<item 16>
Brain
Brain - wikipedia Brain Jump to : navigation , search This article is about the brains of all types of animals , including humans . For information specific to
the human brain , see Human brain . For other uses , see Brain ( disambiguation ) and Brains ( disambiguation ) . Not to be confused with Brane . Brain A
chimpanzee brain Identifiers MeSH D001921 NeuroNames 21 TA A14. 1.03. 001 FMA 50801 Anatomical terminology ( edit on Wikidata ) The brain is an organ that
serves as the center of the nervous system in all vertebrate and most invertebrate animals . The brain is located in the head , usually close to the sensory
organs for senses such as vision . The brain is the most complex organ in a vertebrate 's body . In a human , the cerebral cortex contains approximately 15 --
33 billion neurons , each connected by synapses to several thousand other neurons . These neurons communicate with one another by means of long protoplasmic
fibers called axons , which carry trains of signal pulses called action potentials to distant parts of the brain or body targeting specific recipient cells .
</item 16>

<item 17>
Brain
Most of the brain 's energy consumption goes into sustaining the electric charge ( membrane potential ) of neurons . Most vertebrate species devote between 2 %
and 8 % of basal metabolism to the brain . In primates , however , the percentage is much higher -- in humans it rises to 20 -- 25 % . The energy consumption of
the brain does not vary greatly over time , but active regions of the cerebral cortex consume somewhat more energy than inactive regions ; this forms the basis
for the functional brain imaging methods PET , fMRI , and NIRS . The brain typically gets most of its energy from oxygen - dependent metabolism of glucose (
i.e. , blood sugar ) , but ketones provide a major alternative source , together with contributions from medium chain fatty acids ( caprylic and heptanoic acids
) , lactate , acetate , and possibly amino acids . Functions Model of a neural circuit in the cerebellum , as proposed by James S. Albus . Information from the
sense organs is collected in the brain . There it is used to determine what actions the organism is to take . The brain processes the raw data to extract
information about the structure of the environment .
</item 17>

<item 18>
Brain
The brain processes the raw data to extract information about the structure of the environment . Next it combines the processed information with information
about the current needs of the animal and with memory of past circumstances . Finally , on the basis of the results , it generates motor response patterns .
These signal - processing tasks require intricate interplay between a variety of functional subsystems . The function of the brain is to provide coherent
control over the actions of an animal . A centralized brain allows groups of muscles to be co-activated in complex patterns ; it also allows stimuli impinging
on one part of the body to evoke responses in other parts , and it can prevent different parts of the body from acting at cross-purposes to each other .
Perception Diagram of signal processing in the auditory system . The human brain is provided with information about light , sound , the chemical composition of
the atmosphere , temperature , head orientation , limb position , the chemical composition of the bloodstream , and more . In other animals additional senses
are present , such as the infrared heat - sense of snakes , the magnetic field sense of some birds , or the electric field sense of some types of fish .
</item 18>

<item 19>
Brain
Jump up ^ Armstrong , E ( 1983 ) . `` Relative brain size and metabolism in mammals '' . Science . 220 ( 4603 ) : 1302 -- 1304 . Bibcode : 1983Sci ... 220.1302
A . doi : 10.1126 / science. 6407108 . PMID 6407108 . Jump up ^ Jerison , HJ ( 1973 ) . Evolution of the Brain and Intelligence . Academic Press . pp. 55 -- 74
. ISBN 978 - 0 - 12 - 385250 - 2 . Jump up ^ Parent , A ; Carpenter , MB ( 1995 ) . `` Ch. 1 '' . Carpenter 's Human Neuroanatomy . Williams & Wilkins . ISBN
978 - 0 - 683 - 06752 - 1 . Jump up ^ Pardridge , W ( 2005 ) . `` The Blood - Brain Barrier : Bottleneck in Brain Drug Development '' . NeuroRx. 2 ( 1 ) : 3 --
14 .
</item 19>

<item 20>
Brain
Norepinephrine , which is involved in arousal , comes exclusively from a nearby small area called the locus coeruleus . Other neurotransmitters such as
acetylcholine and dopamine have multiple sources in the brain , but are not as ubiquitously distributed as glutamate and GABA . Electrical activity Brain
electrical activity recorded from a human patient during an epileptic seizure . As a side effect of the electrochemical processes used by neurons for signaling
, brain tissue generates electric fields when it is active . When large numbers of neurons show synchronized activity , the electric fields that they generate
can be large enough to detect outside the skull , using electroencephalography ( EEG ) or magnetoencephalography ( MEG ) . EEG recordings , along with
recordings made from electrodes implanted inside the brains of animals such as rats , show that the brain of a living animal is constantly active , even during
sleep . Each part of the brain shows a mixture of rhythmic and nonrhythmic activity , which may vary according to behavioral state .
</item 20>
=== END ITEM id=b58794f26939ea68 ===
