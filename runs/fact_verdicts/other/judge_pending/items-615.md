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

This file has 5 items.

=== ITEM id=9eca531460fefc6b ===
Gold sentences and facts:
Sentence 0: It is also known as an `` immediate hemolytic transfusion reaction '' . This is a medical emergency as it results from rapid destruction of the donor red blood cells by host antibodies ( IgG , IgM ) . It is usually related to ABO blood group incompatibility - the most severe of which often involves group A red cells being given to a patient with group O type blood . Properdin then binds to complement C3 in the donor blood , facilitating the reaction through the alternate pathway cascade . The donor cells also become coated with IgG and are subsequently removed by macrophages in the reticuloendothelial system ( RES ) . Jaundice and disseminated intravascular coagulation ( DIC ) may also occur . The most common cause is clerical error ( i.e. the wrong unit of blood being given to the patient ) .
  Fact 0.0: The condition is also known as an immediate hemolytic transfusion reaction
  Fact 0.1: The reaction is a medical emergency
  Fact 0.2: The reaction results from rapid destruction of the donor red blood cells by host antibodies
  Fact 0.3: The host antibodies involved are IgG and IgM
  Fact 0.4: The reaction is usually related to ABO blood group incompatibility
  Fact 0.5: The most severe ABO incompatibility often involves group A red cells being given to a patient with group O type blood
  Fact 0.6: Properdin binds to complement C3 in the donor blood
  Fact 0.7: Properdin's binding facilitates the reaction through the alternate pathway cascade
  Fact 0.8: The donor cells become coated with IgG
  Fact 0.9: The IgG-coated donor cells are subsequently removed by macrophages in the reticuloendothelial system (RES)
  Fact 0.10: Jaundice may also occur
  Fact 0.11: Disseminated intravascular coagulation (DIC) may also occur
  Fact 0.12: The most common cause of the reaction is clerical error
  Fact 0.13: Clerical error means the wrong unit of blood being given to the patient

Retrieved items:
<item 1>
Acute hemolytic transfusion reaction
It may also be caused by other non-ABO IgG antibodies such as Rh , Kell , or Duffy . The former results in a severe intravascular hemolysis and the latter
typically causes extravascular hemolysis . The reactions are mediated by cytokines like TNF , IL - 8 , monocyte chemoattractant protein , IL - 1 etc .
Non-immune mediated ( edit ) These occur when RBCs are damaged before transfusion , resulting in hemoglobinemia and hemoglobinuria . Clinical symptoms are nil
or milder . Diagnosis ( edit ) Differential diagnoses ( edit ) Disseminated intravascular coagulation Hemolytic anemia Pulmonary edema Septic shock Management (
edit ) In case of antibody - mediated acute hemolytic transfusion reactions , Immediately discontinue the transfusion while maintaining venous access for
emergency management . Anticipate low blood pressure , kidney failure , and DIC . Prophylactic measures to reduce the risk of renal failure may include low -
dose dopamine , vigorous hydration with intravenous crystalloid solutions ( e.g.
</item 1>

<item 2>
Acute hemolytic transfusion reaction
ISBN 1 - 4051 - 3649 - 9 . Jump up ^ Molthan L , Matulewicz TJ , Bansal - Carver B , Benz EJ ( 1984 ) . `` An immediate hemolytic transfusion reaction due to
anti-C and a delayed hemolytic transfusion reaction due to anti-Ce + e : hemoglobinemia , hemoglobinuria and transient impaired renal function '' . Vox Sang. 47
( 5 ) : 348 -- 53 . doi : 10.1111 / j. 1423 - 0410.1984. tb04138. x . PMID 6438912 . Jump up ^ `` The 2011 National Blood Collection and Utilization Survey
Report '' ( PDF ) . Department of Health and Human Services . Retrieved 21 January 2016 . Jump up ^ Bolton - Maggs , PHB ; Poles , D ; et al . ( The Serious
Hazards of Transfusion ( SHOT ) Steering Group ) ( 2015 ) . The 2014 Annual SHOT Report ( 2015 ) ( PDF ) .
</item 2>

<item 3>
Acute hemolytic transfusion reaction
The 2014 Annual SHOT Report ( 2015 ) ( PDF ) . SHOT . ISBN 978 - 0 - 9558648 - 7 - 2 . ^ Jump up to : Laura , Dean ( 2005 ) . Blood Groups and Red Cell Antigens
. Bethesda , United States : National Center for Biotechnology Information . Retrieved 4 October 2017 . Jump up ^ Harrison 's Principles of Internal Medicine (
18th ed . ) . p. 954 . Jump up ^ `` Transfusion Reactions '' . Retrieved 19 November 2012 . Jump up ^ `` Complications of Transfusion : Transfusion Medicine :
Merck Manual Professional '' .
</item 3>

<item 4>
Acute hemolytic transfusion reaction
About 20 deaths occur annually in the US due to AHTR . Epidemiology ( edit ) Acute hemolytic , immune mediated ( fatal ) - 1 per 250,000 - 600,000 Acute
hemolytic , immune mediated ( nonfatal ) - 1 per 6000 - 33,000 Acute hemolytic , nonimmune - Infrequent References ( edit ) Jump up ^ Covin RB , Evans KS ,
Olshock R , Thompson HW ( 2001 ) . `` Acute hemolytic transfusion reaction caused by anti-Coa '' . Immunohematology. 17 ( 2 ) : 45 -- 9 . PMID 15373591 . Jump
up ^ Hoffbrand , A.V. ; P.A.H. Moss ; J.E. Pettit ( 2006 ) . Essential Haematology : 5th Edition . Blackwell Publishing . ISBN 1 - 4051 - 3649 - 9 .
</item 4>

<item 5>
Acute hemolytic transfusion reaction
Acute hemolytic transfusion reaction - wikipedia Acute hemolytic transfusion reaction Jump to : navigation , search This article may be too technical for most
readers to understand . Please help improve it to make it understandable to non-experts , without removing the technical details . ( January 2018 ) ( Learn how
and when to remove this template message ) An acute hemolytic transfusion reaction ( AHTR ) is a type of transfusion reaction that is associated with hemolysis
. It occurs very soon after the transfusion , and within 24 hrs post-transfusion . It can occur quickly upon transfusing a few milliliters , or up to 1 -- 2
hours post-transfusion . It is also known as an `` immediate hemolytic transfusion reaction '' . This is a medical emergency as it results from rapid
destruction of the donor red blood cells by host antibodies ( IgG , IgM ) . It is usually related to ABO blood group incompatibility - the most severe of which
often involves group A red cells being given to a patient with group O type blood .
</item 5>

<item 6>
Acute hemolytic transfusion reaction
Properdin then binds to complement C3 in the donor blood , facilitating the reaction through the alternate pathway cascade . The donor cells also become coated
with IgG and are subsequently removed by macrophages in the reticuloendothelial system ( RES ) . Jaundice and disseminated intravascular coagulation ( DIC ) may
also occur . The most common cause is clerical error ( i.e. the wrong unit of blood being given to the patient ) .
</item 6>

<item 7>
Acute hemolytic transfusion reaction
Macrophages then recognise these IgG antibodies and engulf these red blood cells , removing the red blood cells from the blood circulation into liver and spleen
. These red blood cells are then destroyed by macrophages in these organs . Anti-Rh antibodies most commonly directed this type of reaction . This process is
much more controlled when compared with intravascular haemolysis . Liver has adequate capacity in processing the bilirubin . Therefore , jaundice rarely occurs
. Signs and symptoms ( edit ) Early signs are fever , low blood pressure , anxiety , and red - colored urine . Late signs are generalized bleeding , caused by
disseminated intravascular coagulation , and low blood pressure . Laboratory assessment is based on a positive Direct Antiglobulin Test ( DAT ) , a decrease in
serum haptoglobin , and an increase in blood levels of the enzyme lactate dehydrogenase and indirect bilirubin levels . Pathophysiology ( edit ) Immune mediated
( edit ) This may be caused by preformed IgM anti-A , anti-B or both .
</item 7>

<item 8>
Acute hemolytic transfusion reaction
Types ( edit ) Acute hemolytic transfusion reactions are divided into two types . Intravascular haemolysis ( edit ) The most common cause of this reaction is
ABO blood groups incompatibility , secondary to human errors . In this process , the donor 's red blood cells are destroyed by recipient 's preformed antibodies
through the activation of complement system . Thus , the donor 's red blood cells break open and releases haemoglobin into the blood . The haemoglobin is then
excreted into urine , causes haemoglobinuria . Meanwhile , haemoglobin can also pass through the liver system and process into bilirubin , which accumulates
under the skin , causing jaundice . The release of red blood cell debris and the activation of complement system causes uncontrolled clotting ( disseminated
intravascular coagulation ) and circulatory shock . Extravascular haemolysis ( edit ) In this case , the donor 's red blood cells are recognised and bound to
IgG antibodies .
</item 8>

<item 9>
Acute hemolytic transfusion reaction
, lactated Ringer 's solution or normal saline ) , and osmotic diuresis with mannitol . If DIC is documented and bleeding requires treatment , transfusions of
frozen plasma , pooled cryoprecipitates for fibrinogen , and / or platelet concentrates may be indicated . In case of non-antibody mediated AHR This does not
require rigorous management . Diuresis induced by an infusion of normal saline until the intense red color of hemoglobinuria ceases is usually adequate
treatment . Prognosis ( edit ) The major complication is that the hemoglobin , released by the destruction of red blood cells , may cause acute kidney failure (
also known as the `` oliguric phase '' ) . About 20 deaths occur annually in the US due to AHTR .
</item 9>

<item 10>
Acute hemolytic transfusion reaction
the wrong unit of blood being given to the patient ) . Contents ( hide ) 1 Epidemiology 2 Types 2.1 Intravascular haemolysis 2.2 Extravascular haemolysis 3
Signs and symptoms 4 Pathophysiology 4.1 Immune mediated 4.2 Non-immune mediated 5 Diagnosis 5.1 Differential diagnoses 6 Management 7 Prognosis 8 Epidemiology
9 References Epidemiology ( edit ) In the USA in 2011 there were 48 episodes of acute hemolysis due to a mismatch in ABO blood type ( 1 in 495,207 blood
components transfused ) and 168 episodes of hemolysis due to other causes ( 1 in 124,525 blood components transfused ) . In the UK in 2014 there were 18
episodes of hemolysis due to other causes ( 1 in 147,972 blood components transfused ) . Types ( edit ) Acute hemolytic transfusion reactions are divided into
two types .
</item 10>
=== END ITEM id=9eca531460fefc6b ===

=== ITEM id=cae52fd9bd83870d ===
Gold sentences and facts:
Sentence 0: The new season of The Little Couple premiered on September 19 , 2017 .
  Fact 0.0: A new season of The Little Couple premiered on September 19, 2017.

Retrieved items:
<item 1>
The Little Couple
The Little Couple - wikipedia The Little Couple Jump to : navigation , search The Little Couple Genre Reality Starring Bill Klein Jennifer Arnold - Klein
William Rijin Klein Zoey Nidhi Klein Country of origin United States Original language ( s ) English No. of seasons 8 No. of episodes 134 Production Executive
producer ( s ) Eric Schotz Ruth Rivin Melissa Tallerine Producer ( s ) Elizabeth Massie Oliver Oertel Sonya Gay Bourn Editor ( s ) Adrian Herrera Paul Yates
Ryan Ely Scott Reynolds Camera setup Multiple Running time 22 to 24 minutes Production company ( s ) LMNO Productions Release Original network TLC Picture
format 480i ( SDTV ) 1080i ( HDTV ) Original release May 26 , 2009 ( 2009 - 05 - 26 ) -- present External links Website www.thelittlecouple.net The Little
Couple is an American reality television series on TLC that debuted May 26 , 2009 . The series features Bill Klein , a businessman , and Dr. Jennifer Arnold , a
neonatologist , who both have skeletal dysplasia .
</item 1>

<item 2>
The Little Couple
2012 ) Anderson ( March 20 , 2012 ) Episodes ( edit ) Season Episodes Originally aired First aired Last aired 14 May 26 , 2009 August 4 , 2009 18 October 27 ,
2009 February 23 , 2010 19 June 1 , 2010 December 7 , 2010 24 May 31 , 2011 November 1 , 2011 5 35 March 20 , 2012 October 15 , 2013 6 16 March 4 , 2014 June 17
, 2014 7 12 December 2 , 2014 June 30 , 2015 8 10 January 5 , 2016 March 8 , 2016 Season 1 ( 2009 ) ( edit ) No. in series No. in season Title Original air date
0 0 `` Little People : Just Married '' January 19 , 2009 ( 2009 - 01 - 19 ) Bill Klein and Jennifer Arnold are introduced in this one - hour special following
them before , during , and after their wedding .
</item 2>

<item 3>
The Little Couple
6 81 `` A Store is Born '' April 3 , 2012 ( 2012 - 04 - 03 ) 0.82 Bill needs to renovate his new pet store and hire employees . Judy helps Bill interview
potential employees and Jen gives her opinion on the design . 7 82 `` A Very Klein Christmas '' April 10 , 2012 ( 2012 - 04 - 10 ) 0.87 Bill and Jen are having
a big holiday celebration with both their families in their new house . 8 83 `` Ready , Set , Relax ! '' April 10 , 2012 ( 2012 - 04 - 10 ) 0.84 Between their
recent surrogacy attempt and the busy holidays , life has become very stressful for Bill and Jen . Bill takes Jen to Galveston for a surprise weekend at the
beach . 9 84 `` Grand Opening Weekend '' April 17 , 2012 ( 2012 - 04 - 17 ) 0.68 It 's Grand Opening Weekend for Bill 's new pet store . Jen finds out she needs
to get to Los Angeles for an egg extraction during the celebration .
</item 3>

<item 4>
The Little Couple
Arnold is a neonatologist who works at the Texas Children 's Hospital , and Klein is a medical supplies and telemarketing businessman . They were originally
introduced in a one - hour TLC special , Little People : Just Married . Season 1 of the show premiered on May 26 , 2009 . Season 2 premiered on October 27 ,
2009 . On February 22 , 2010 , TLC renewed The Little Couple for a third season consisting of 20 episodes . The mid-season finale aired after 9 episodes on July
27 , 2010 , and season 3 returned on October 12 , 2010 . It was announced on Facebook that the show would be returning for its 4th season on May 31 , 2011 .
Again , the season was split , with the second half of season 4 premiering on September 27 , 2011 . In February 2012 , Klein opened Rocky&Maggie in Rice Village
Houston . named after their pets Chihuahua Rocky and rescue mutt terrier Maggie . Arnold 's mother Judy manages the store .
</item 4>

<item 5>
The Little Couple
9 135 `` New Challenges '' March 1 , 2016 ( 2016 - 03 - 01 ) N / A Jen and Bill have a night out just for adults at a local escape room . Meanwhile , Zoey has
her first Indian dance lesson ; and the family attends a Chinese lantern festival in Houston . 10 136 `` A Little 4 - 1 - 1 '' March 8 , 2016 ( 2016 - 03 - 08 )
N / A Bill and Jen answer questions and go over topics like parenting , issues from being little people , and having their own television show . References (
edit ) Jump up ^ `` TLC Heats Up Summer Schedule with New Premieres '' . The Futon Critic. April 27 , 2009 . Retrieved April 19 , 2013 . Jump up ^ Srikameswaran
, Anita ( August 7 , 2001 ) . `` Meet Dr. Arnold '' . Post-Gazette . Retrieved August 6 , 2013 . Jump up ^ George , Cindy ( May 24 , 2009 ) .
</item 5>

<item 6>
The Little Couple
15 125 `` Jen 's Big 4 - 0 '' June 10 , 2014 ( 2014 - 06 - 10 ) 2.90 Jen gets ready to turn 40 and thinks the family are going to the beach in Galveston , Texas
, but Bill has a surprise in store for her milestone birthday . 16 126 `` I Do ... Again '' June 17 , 2014 ( 2014 - 06 - 17 ) 3.06 Bill reveals the vow renewal
he has been planning and high winds put the ceremony in jeopardy . Season 7 ( 2014 -- 15 ) ( edit ) No. in season No. in series Title Original air date U.S.
viewers ( million ) 127 `` Have a Little Faith '' December 2 , 2014 ( 2014 - 12 - 02 ) 2.61 Will and Zoey are baptized in Florida . Later , the family takes a
trip to Washington , D.C.
</item 6>

<item 7>
The Little Couple
in season No. in series Title Original air date U.S. viewers ( millions ) 111 `` Zoey Makes 4 '' March 4 , 2014 ( 2014 - 03 - 04 ) 3.89 Jen and Bill go on a
trip to India to pick up their adopted daughter , Zoey , but they wonder how Will will react upon meeting his new baby sister . 112 `` The Unexpected '' March
11 , 2014 ( 2014 - 03 - 11 ) 3.16 Jen begins to feel ill on the way to New Delhi while she and Bill are in India to pick up their daughter , Zoey . She must
make a difficult decision in which she has to leave New Delhi and return to the U.S , affecting the whole family . 113 `` We 're in This Together '' March 18 ,
2014 ( 2014 - 03 - 18 ) 3.21 Jen finds out she has cancer and must go through treatment . Afterwards , the family decorates for Christmas .
</item 7>

<item 8>
The Little Couple
22 73 `` The Start of Something Big '' October 25 , 2011 ( 2011 - 10 - 25 ) 1.12 Bill and Jen ' must decide if they are willing to have their two embryos go
through genetic testing . 23 74 `` A Little More Q & A '' October 25 , 2011 ( 2011 - 10 - 25 ) 1.14 Bill and Jen take viewer questions and an inside view of the
past four seasons . 24 75 `` Are We Pregnant ? '' November 1 , 2011 ( 2011 - 11 - 01 ) 1.50 Bill and Jen 's embryos have thawed and now it 's time to transfer
them to their surrogate . Season 5 ( 2012 -- 13 ) ( edit ) No. in series No. in season Title Original air date U.S. viewers ( millions ) 76 `` Getting Back on
Track '' March 20 , 2012 ( 2012 - 03 - 20 ) 1.11 Bill and Jen are ready to move forward following their surrogate 's miscarriage .
</item 8>

<item 9>
The Little Couple
12 138 `` A Little Q&A '' June 30 , 2015 ( 2015 - 06 - 30 ) 1.44 Jen and Bill answer questions from their fans about their lives and feelings . Season 8 ( 2016
) ( edit ) No. in season No. in series Title Original air date U.S. viewers ( million ) 127 `` Zoey 's 4th Birthday '' January 5 , 2016 ( 2016 - 01 - 05 ) 2.61
In the Season 10 premiere , Zoey 's about to turn 4 , and Jen decides on a princess tea party theme for her celebration , but Bill worries that her planning is
a bit over the top . 128 `` Back to School '' January 12 , 2016 ( 2016 - 01 - 12 ) 2.09 The kids get haircuts as the new school year approaches . Also : Bill
takes Will grocery shopping for his lunches ; and Jen and Zoey go for a mani - pedi . 129 `` Safety First ! ''
</item 9>

<item 10>
The Little Couple
`` ' The Little Couple ' Season 6 to Premiere Tuesday , March 4 on TLC '' . TV by the Numbers ( Press release ) . Retrieved February 5 , 2014 . Jump up ^ ``
Tuesday 's Cable Ratings : 10 - 19 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 10 - 26 - 10 '' . The Futon Critic . Jump up ^ ``
Tuesday 's Cable Ratings : 11 - 2 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 11 - 9 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday
's Cable Ratings : 11 - 23 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 11 - 30 - 10 '' . The Futon Critic . ^ Jump up to : `` Tuesday
's Cable Ratings : 5 - 31 - 11 '' . The Futon Critic .
</item 10>
=== END ITEM id=cae52fd9bd83870d ===

=== ITEM id=6c60a97ccfcf6aa8 ===
Gold sentences and facts:
Sentence 0: Year Film Role Notes Dumb and Dumber State Trooper Down Periscope E.T. `` Sonar '' Lovacelli RocketMan Fred Z . Randall Wag the Dog Pet Wrangler Space Ghost Coast to Coast Himself 1 episode 1998 Half Baked Kenny Davis There 's Something About Mary Hitchhiker ( uncredited ) Dog Park Callum Ned 's Newt Newton ( voice ) Mr. Headmistress Tucker 1999 Superstar Slater 2000 The Whole Nine Yards Special Agent Steve Hanson Big Money Hustlas Officer Harry Cox Becoming Dick Richard Breggs Freddy Got Fingered Darren Gary & Mike Mike Bonner ( voice ) 2002 Back by Midnight Sheriff Hubbard Sorority Boys Doofer / Roberta 2003 Family Tree Jake Kart Racer Zee 2005 Lucky 13 Bleckman Because of Winn - Dixie Policeman Robots Lugnut ( voice ) 2006 Employee of the Month Russell Porpis - Gunders Surf School Rip Ergo Proxy Head Dog Cop ( voice ) 1 episode 2007 Meet the Robinsons Carl ( voice ) The Dukes of Hazzard : The Beginning Sheriff Rosco P. Coltrane 2008 Bachelor Party 2 : The Last Temptation Derek Madagascar : Escape 2 Africa Giraffe ( voice ) 2009 Fudgy Wudgy Fudge Face Elmore P. Fudge My Life in Ruins Big Al Sawchuck 2009 The Haunted World of El Superbeasto Gerard the Exterminator ( voice ) 2011 Spooky Buddies Warwick the Warlock Lloyd the Conqueror Vulcan Dahmer Vs. Gacy God Dan Vs . Hiram Episode : Technology Robot Chicken Professor Cornelius Q. Quibblefingers ( voice ) 1 episode ; also writes 4 episodes 2012 The High Fructose Adventures of Annoying Orange Apple ( voice ) Robot and Monster Monster ( voice ) Main Role 2014 Back in the Day Skunk 2015 Jake and the Never Land Pirates Captain Frost ( voice ) Penn Zero : Part - Time Hero Helper Hue ( voice ) 2016 Sausage Party Ketchup Bottle / Drug Dealer / Baba Ganoush ( voice ) Skylanders Academy Hugo ( voice ) 2017 - present Puppy Dog Pals Bob ( voice ) Also show creator
  Fact 0.0: The listed performer had the role State Trooper in Dumb and Dumber.
  Fact 0.1: The listed performer appeared in Down Periscope, with no role given.
  Fact 0.2: The listed performer had the role 'Sonar' Lovacelli in E.T.
  Fact 0.3: The listed performer had the role Fred Z. Randall in RocketMan.
  Fact 0.4: The listed performer had the role Pet Wrangler in Wag the Dog.
  Fact 0.5: The listed performer had the role Himself in Space Ghost Coast to Coast, for 1 episode.
  Fact 0.6: In 1998, the listed performer had the role Kenny Davis in Half Baked.
  Fact 0.7: In 1998, the listed performer had the role Hitchhiker, uncredited, in There's Something About Mary.
  Fact 0.8: In 1998, the listed performer had the role Callum in Dog Park.
  Fact 0.9: In 1998, the listed performer had the role Newton, a voice role, in Ned's Newt.
  Fact 0.10: In 1998, the listed performer had the role Tucker in Mr. Headmistress.
  Fact 0.11: In 1999, the listed performer had the role Slater in Superstar.
  Fact 0.12: In 2000, the listed performer had the role Special Agent Steve Hanson in The Whole Nine Yards.
  Fact 0.13: In 2000, the listed performer had the role Officer Harry Cox in Big Money Hustlas.
  Fact 0.14: In 2000, the listed performer had the role Richard Breggs in Becoming Dick.
  Fact 0.15: In 2000, the listed performer had the role Darren in Freddy Got Fingered.
  Fact 0.16: In 2000, the listed performer had the role Mike Bonner, a voice role, in Gary & Mike.
  Fact 0.17: In 2002, the listed performer had the role Sheriff Hubbard in Back by Midnight.
  Fact 0.18: In 2002, the listed performer had the role Doofer / Roberta in Sorority Boys.
  Fact 0.19: In 2003, the listed performer had the role Jake in Family Tree.
  Fact 0.20: In 2003, the listed performer had the role Zee in Kart Racer.
  Fact 0.21: In 2005, the listed performer had the role Bleckman in Lucky 13.
  Fact 0.22: In 2005, the listed performer had the role Policeman in Because of Winn-Dixie.
  Fact 0.23: In 2005, the listed performer had the role Lugnut, a voice role, in Robots.
  Fact 0.24: In 2006, the listed performer had the role Russell Porpis-Gunders in Employee of the Month.
  Fact 0.25: In 2006, the listed performer had the role Rip in Surf School.
  Fact 0.26: In 2006, the listed performer had the role Head Dog Cop, a voice role, for 1 episode, in Ergo Proxy.
  Fact 0.27: In 2007, the listed performer had the role Carl, a voice role, in Meet the Robinsons.
  Fact 0.28: In 2007, the listed performer had the role Sheriff Rosco P. Coltrane in The Dukes of Hazzard: The Beginning.
  Fact 0.29: In 2008, the listed performer had the role Derek in Bachelor Party 2: The Last Temptation.
  Fact 0.30: In 2008, the listed performer had the role Giraffe, a voice role, in Madagascar: Escape 2 Africa.
  Fact 0.31: In 2009, the listed performer had the role Fudge Face Elmore P. Fudge in Fudgy Wudgy.
  Fact 0.32: In 2009, the listed performer had the role Big Al Sawchuck in My Life in Ruins.
  Fact 0.33: In 2009, the listed performer had the role Gerard the Exterminator, a voice role, in The Haunted World of El Superbeasto.
  Fact 0.34: In 2011, the listed performer had the role Warwick the Warlock, Lloyd the Conqueror, and Vulcan in Spooky Buddies.
  Fact 0.35: In 2011, the listed performer had the role God in Dahmer Vs. Gacy.
  Fact 0.36: In 2011, the listed performer had the role Robot in Dan Vs. Hiram, Episode: Technology.
  Fact 0.37: In 2011, the listed performer had the role Professor Cornelius Q. Quibblefingers, a voice role, for 1 episode, in Robot Chicken.
  Fact 0.38: The listed performer also wrote 4 episodes of Robot Chicken.
  Fact 0.39: In 2012, the listed performer had the role Apple, a voice role, in The High Fructose Adventures of Annoying Orange.
  Fact 0.40: In 2012, the listed performer had the role Monster, a voice role and a main role, in Robot and Monster.
  Fact 0.41: In 2014, the listed performer had the role Skunk in Back in the Day.
  Fact 0.42: In 2015, the listed performer had the role Captain Frost, a voice role, in Jake and the Never Land Pirates.
  Fact 0.43: In 2015, the listed performer had the role Helper Hue, a voice role, in Penn Zero: Part-Time Hero.
  Fact 0.44: In 2016, the listed performer had the role Ketchup Bottle / Drug Dealer / Baba Ganoush, a voice role, in Sausage Party.
  Fact 0.45: In 2016, the listed performer had the role Hugo, a voice role, in Skylanders Academy.
  Fact 0.46: From 2017 to the present, the listed performer had the role Bob, a voice role, in Puppy Dog Pals.
  Fact 0.47: The listed performer is also the creator of Puppy Dog Pals.

Retrieved items:
<item 1>
California Highway Patrol
Peyer declined to provide a sample , nor explain why he declined to do so . Media references ( edit ) CHiPs was a fictional television drama show ( 1977 - 1983
) about the CHP , and the CHP helped out in the 1955 TV show Highway Patrol starring Broderick Crawford . Also the CHiPs TV series was made into a modern
television film called CHiPs ' 99 . A comical motion picture version of the show has been released in 2017 ( CHiPS ) but it has not been endorsed by the CHP at
all . Former CHP Commissioner Maury Hannigan was the host of the syndicated TV series Real Stories of the Highway Patrol , which aired in the mid-to - late
1990s . The show featured not just the CHP , but also the Minnesota State Patrol , the Nevada Highway Patrol , the Alaska State Troopers , the South Dakota
Highway Patrol , the Rhode Island State Police , the Massachusetts State Police , the West Virginia State Police and many other state police and highway patrol
agencies in the United State of America , and in one episode , the Royal Newfoundland Constabulary .
</item 1>

<item 2>
Harland Williams
Williams created the Disney Junior series Puppy Dog Pals that debuted in 2017 . Filmography ( edit ) Year Film Role Notes Dumb and Dumber State Trooper Down
Periscope E.T. `` Sonar '' Lovacelli RocketMan Fred Z . Randall Wag the Dog Pet Wrangler Space Ghost Coast to Coast Himself 1 episode 1998 Half Baked Kenny
Davis There 's Something About Mary Hitchhiker ( uncredited ) Dog Park Callum Ned 's Newt Newton ( voice ) Mr.
</item 2>

<item 3>
Graph query row:
person: Harland Williams
work: Dumb and Dumber
relationship: RELATED_TO
</item 3>

<item 4>
The Dukes of Hazzard (film)
Controversy ( edit ) Before the release of this film , Warner Bros. reportedly paid $17.5 million to the producer of Moonrunners , the movie that inspired the
television series . This was soon followed by a claim from screenwriter Gy Waldron . The Hollywood Reporter reported that James Best , who portrayed Rosco P.
Coltrane in the original series , filed suit in late July 2011 over royalties he was contracted to receive over spinoffs that `` used his identity '' . Ben
Jones , who played Cooter Davenport in the original series , criticized the film for its emphasis on sexual content , suggesting that the original series was
more family - oriented and not as sexualized . He called for fans of the television series to boycott the film `` unless they clean it up before the August 5th
release date . '' Some have countered that the original series also contained sexual themes , primarily Catherine Bach 's ( Daisy Duke ) much - displayed ``
short shorts '' ( which have become so ubiquitous in American culture that skimpy blue jean cutoff shorts are now often simply called `` Daisy Dukes '' ) .
</item 4>

<item 5>
Robbie Coltrane
Sgt . Troy 1985 Defence of the Realm Leo McAskey 1986 Caravaggio Scipione 1986 Mona Lisa Thomas Eat the Rich Jeremy 1988 Fruit Machine , The The Fruit Machine
Annabelle 1989 Henry V Falstaff 1989 Bert Rigby , You 're a Fool Sid Trample 1989 Let It Ride Ticket Seller 1989 Danny , the Champion of the World Victor Hazell
1989 Slipstream Montclaire 1990 Midnight Breaks Fat 1990 Nuns on the Run Charlie McManus / Sister Inviolata 1990 Perfectly Normal Alonzo Turner 1991 Pope Must
Die , The The Pope Must Die The Pope 1991 Triple Bogey on a Par Five Hole Steffano Baccardi Oh , What a Night Todd Nominated -- Genie Award for Best Performance
by an Actor in a Supporting Role 1993 Boswell & Johnson 's Tour of the Western Isles Dr. Samuel Johnson 1993 Adventures of Huck Finn , The The Adventures of
Huck Finn Duke 1995 GoldenEye Valentin Dmitrovich Zukovsky 1997 Buddy Dr.
</item 5>

<item 6>
The Dukes of Hazzard (film)
The characters are now campus security officers , who give a warning to the Duke boys for driving too slowly . Paul Soter appears as TV newsman Rick Shakely ,
who is reporting from the Hazzard Road Rally . Charlie Finn , who played a dimwitted fast - food employee in Super Troopers , appears as a dimwitted geology
student who assists the Duke boys with the coal samples . Other notable cameos During the bar - fight scene , Indy - car driver A.J. Foyt IV appears as himself
. Bloopers roll under the ending credits , one of which features Rip Taylor interrupting the bedroom scene with Luke and the two college girls . Taylor had
previously appeared with Knoxville in Jackass : The Movie . Production ( edit ) Stunts ( edit ) Knoxville said he was initially reluctant to take on the role ,
but was persuaded by script changes and the presence of Dan Bradley as stunt coordinator and second unit for the car chase scenes . Knoxville praised him ,
saying , `` everyone in Hollywood wants Dan Bradley to shoot their car stuff '' . Locations ( edit ) The majority of the film was shot in and around Clinton ,
Louisiana .
</item 6>

<item 7>
Harland Williams
Headmistress Tucker 1999 Superstar Slater 2000 The Whole Nine Yards Special Agent Steve Hanson Big Money Hustlas Officer Harry Cox Becoming Dick Richard Breggs
Freddy Got Fingered Darren Gary & Mike Mike Bonner ( voice ) 2002 Back by Midnight Sheriff Hubbard Sorority Boys Doofer / Roberta 2003 Family Tree Jake Kart
Racer Zee 2005 Lucky 13 Bleckman Because of Winn - Dixie Policeman Robots Lugnut ( voice ) 2006 Employee of the Month Russell Porpis - Gunders Surf School Rip
Ergo Proxy Head Dog Cop ( voice ) 1 episode 2007 Meet the Robinsons Carl ( voice ) The Dukes of Hazzard : The Beginning Sheriff Rosco P. Coltrane 2008 Bachelor
Party 2 : The Last Temptation Derek Madagascar : Escape 2 Africa Giraffe ( voice ) 2009 Fudgy Wudgy Fudge Face Elmore P.
</item 7>

<item 8>
The Dukes of Hazzard (film)
Locations ( edit ) The majority of the film was shot in and around Clinton , Louisiana . The street scenes are set in Atlanta , but filmed in the New Orleans
Central Business District , and the university scenes were shot on the campus of Louisiana State University . Reception ( edit ) Box office ( edit ) The film
was number one at the box office its opening weekend and grossed $30.7 million on 3,785 screens . It also had an adjusted - dollar rank of number 24 all - time
for August releases . The film eventually collected $111 million worldwide , although it was much less successful financially outside the United States .
Critical reception ( edit ) Roger Ebert gave the film one star , calling it a `` lame - brained , outdated wheeze '' and wondered that Burt Reynolds ' part in
the film is `` karma-wise ... the second half of what Smokey and the Bandit was the first half of '' . Ebert also named it the second - worst film of the year
and Richard Roeper named it the worst film of 2005 .
</item 8>

<item 9>
Geoffrey Palmer (actor)
( 1973 ) as Examinator Doctor / Basil Keyes The Battle of Billy 's Pond ( 1976 ) - First Policeman The Outsider ( 1979 ) as Colonel Wyndham The Honorary Consul
( 1983 ) as Belfrage : British Ambassador A Zed & Two Noughts ( 1985 ) as Fallast Clockwise ( 1986 ) as Headmaster A Fish Called Wanda ( 1988 ) as Judge Hawks (
1988 ) as SAAB Salesman The Madness of King George ( 1994 ) as Warren Mrs. Brown ( 1997 ) as Henry Ponsonby Tomorrow Never Dies ( 1997 ) as Admiral Roebuck
Stiff Upper Lips ( 1998 ) as His Butler 's Voice Anna and the King ( 1999 ) as Lord John Bradley Rat ( 2000 ) as The Doctor Peter Pan ( 2003 ) as Sir Edward
Quiller Couch Picadilly Jim ( 2005 ) - Bayliss The Pink Panther 2 ( 2009 ) as Joubert W.E. ( 2011 ) as Stanley Baldwin Lost Christmas ( 2011 ) as Dr.
</item 9>

<item 10>
California Highway Patrol
They spotted the car , fell in behind , called for backup , and began the stop procedure . When the suspects ' vehicle came to a halt in the parking lot , the
driver was instructed to step out of the vehicle and spread his hands on the hood . Gore approached him and Frago moved to the passenger side . The passenger
side door suddenly swung open and the passenger sprung out , firing at Frago , who fell with two shots in his chest . The gunman , later identified as Jack
Twinning , then turned and fired once at Gore , who returned fire . In that moment the driver , Bobby Davis , turned and shot Gore twice at close range . Both
officers died instantly . When Officers James Pence and George Alleyn drove in moments later , they could not see suspects or other officers , but both
immediately came under fire . Pence put out an 11 ‐ 99 call ( `` officer down '' ) then took cover behind the passenger door . Alleyn grabbed his shotgun , and
positioned himself behind the driver - side door . Both officers were mortally wounded in the ensuing exchange , and one suspect was hit .
</item 10>

<item 11>
The Dukes of Hazzard (film)
They are later arrested by Atlanta Police after running from campus police . Back in Hazzard , Daisy learns , with the help of Sheriff 's Deputy Enos Strate (
Michael Weston ) , that Billy Prickett has been hired by Boss Hogg to participate in the rally as a ringer . Boss Hogg then heads to Atlanta , where he informs
the Duke boys , in lock - up , that they are too late to stop him and reveals that the vote on Hogg 's proposition is at the same time as the rally , explaining
Billy Prickett 's involvement . During a transfer from detainment , Daisy helps the boys escape from the patrol car , and they speed home to try to inform the
townsfolk , escaping Atlanta Police , and the Georgia State Patrol after Bo outmaneuvers the city cops . Upon returning home , the Dukes discover that Boss Hogg
and Rosco had taken Uncle Jesse and Pauline hostage , an obvious trap for the boys , and that Billy is in on the scheme because he is ashamed of the town 's low
status .
</item 11>

<item 12>
The Dukes of Hazzard (film)
References ( edit ) Jump up ^ `` Johnny Knoxville interview for Dukes Of Hazzard '' . Web.archive.org. 2007 - 12 - 28 . Archived from the original on December
28 , 2007 . Retrieved 2012 - 03 - 20 . Jump up ^ `` Top August Opening Weekends at the Box Office '' . Boxofficemojo.com . Retrieved 2012 - 03 - 20 . Jump up ^
Roger Ebert Reviews The Dukes of Hazzard Jump up ^ `` Ebert and Roeper 's Worst of 2005 '' . Rope Of Silicon.com . Jump up ^ `` Dukes of Hazzard , The ( 2005 )
: Reviews '' . Metacritic . Retrieved 2012 - 03 - 20 . Jump up ^ `` Archived copy '' . Archived from the original on 2013 - 01 - 25 . Retrieved 2012 - 05 - 02 .
Jump up ^ `` ' Dukes of Hazzard ' Sheriff Sues Warner Bros.
</item 12>

<item 13>
The Dukes of Hazzard (film)
Gainey as Sheriff Rosco P. Coltrane Michael Weston as Deputy Enos Strate Lynda Carter as Pauline James Roday as Billy Prickett Kevin Heffernan as Derek `` Sheev
'' Sheevington Nikki Griffin as Katie - Lynn Johnson Jacqui Maxwell as Annette Alice Greczyn as Laurie Pullman Junior Brown as The Balladeer ( narrator ) Joe
Don Baker as Governor Jim Applewhite Barry Corbin as Bill Pullman Andrew Prine as Angry Man Randy Orton as Bo Duke ( Stunt double ) Cameos ( edit ) All five
members of the comedy film troupe Broken Lizard make appearances in the film , classified as cameos , except for Kevin Heffernan , who had a larger speaking
role ( Sheev ) . Broken Lizard cameos Steve Lemme appears as Jimmy Pullman , the son of Bill Pullman , in an early car chase scene in which he accidentally
shoots the inside of his father 's truck . Jay Chandrasekhar and Erik Stolhanske reprise their roles as Ramathorn and Rabbit from the Broken Lizard comedy ,
Super Troopers .
</item 13>

<item 14>
The Dukes of Hazzard (film)
The cousins ' primary mode of transportation is an orange 1969 Dodge Charger that the boys affectionately refer to as the `` General Lee '' . Along the way ,
the family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg , widely known as `` Boss Hogg '' ( Burt Reynolds ) , and his willing but
dimwitted henchman , Sheriff Rosco P. Coltrane ( M.C. Gainey ) . After Rosco has the General Lee impounded after Bo and Luke 's attempt to run away from a
daughter of one their many moonshine customers , Billy Prickett ( James Roday ) , a famous stock - car driver , enters Hazzard to participate in the rally .
Meanwhile , Rosco plants a fake moonshine still ( `` ' cause he 's too dumb to find the real one '' ) in Uncle Jesse 's barn and seizes the Duke property in the
interest of eminent domain for Boss Hogg , forcing the family to temporarily reside with neighbor and Uncle Jesse 's love - interest , Pauline ( Lynda Carter )
.
</item 14>

<item 15>
The Dukes of Hazzard (film)
The Dukes of Hazzard ( film ) - wikipedia The Dukes of Hazzard ( film ) Jump to : navigation , search The Dukes of Hazzard Theatrical release poster Directed by
Jay Chandrasekhar Produced by Bill Gerber Screenplay by John O'Brien Story by John O'Brien Jonathan L. Davis Based on Characters by Gy Waldron Starring Johnny
Knoxville Seann William Scott Jessica Simpson Burt Reynolds Willie Nelson Narrated by Junior Brown Music by Nathan Barr Cinematography Lawrence Sher Edited by
Lee Haxall Myron I. Kerstein Production company Village Roadshow Pictures Distributed by Warner Bros. Pictures Release date August 5 , 2005 ( 2005 - 08 - 05 )
Running time 104 minutes Country United States Language English Budget $50 million Box office $111.1 million The Dukes of Hazzard is a 2005 American buddy
comedy road film based on the television series , The Dukes of Hazzard . The film was directed by Jay Chandrasekhar and released on August 5 , 2005 , by Warner
Bros. Pictures .
</item 15>

<item 16>
The Dukes of Hazzard (film)
According to review aggregator Rotten Tomatoes , 14 % of critics gave the film positive reviews , based on 168 reviews ; the website 's consensus called the
film `` A dumb , goofy , and vacuous adaptation of a TV show where plot is simply an excuse to string together the car chases . '' The film received an average
rating of 33 % on Metacritic based on 36 reviews , indicating `` Generally unfavorable reviews . '' Longtime fans of the original Dukes of Hazzard series were
generally disappointed by the film . Awards ( edit ) At the 26th Golden Raspberry Awards , the film received seven nominations , but did not win any .
</item 16>

<item 17>
California Highway Patrol
Of the incident , Ronald Reagan , who was governor of California at the time , said the following words : `` If anything worthwhile comes of this tragedy , it
should be the realization by every citizen that often the only thing that stands between them and losing everything they hold dear ... is the man wearing a
badge . '' An emotionally charged follow - up investigation followed the incident , but eventually led to a complete revision of procedures during high - risk
and felony stops . Firearms procedures have also changed fundamentally due to this incident , and physical methods of arrest have been improved . The police
baton and pepper spray have been added to the officer 's arsenal , with more in ‐ depth training in their use . The 25th anniversary of the Newhall Incident was
observed on April 6 , 1995 , at the present Newhall Area office , where a brick memorial pays tribute to Officers James Pence ( 6885 ) , Roger Gore ( 6547 ) ,
Walt Frago ( 6520 ) and George Alleyn ( 6290 ) .
</item 17>

<item 18>
The Dukes of Hazzard (film)
www.usatoday.com . January 5 , 2006 . Retrieved 2008 - 07 - 31 . Jump up ^ Wurm , Gerald . `` Dukes of Hazzard , The ( Comparison : Theatrical Cut - Unrated
Edition ) - Movie-Censorship.com '' . www.movie-censorship.com . External links ( edit ) Wikimedia Commons has media related to The Dukes of Hazzard ( film ) .
Wikiquote has quotations related to : The_Dukes_of_Hazzard_ ( film ) The Dukes of Hazzard on IMDb The Dukes of Hazzard at AllMovie The Dukes of Hazzard at Box
Office Mojo The Dukes of Hazzard at Rotten Tomatoes The Dukes of Hazzard at HazzardNet.com The Dukes of Hazzard Episodes Characters Bo Duke Luke Duke Daisy Duke
Sheriff Rosco P. Coltrane Boss Hogg Television films The Dukes of Hazzard : Reunion !
</item 18>

<item 19>
Harland Williams
Finding a creative outlet in poetry and painting while working as a forest ranger for five years after dropping out of Sheridan College , Williams set his goals
to leave the forest as a stand - up comic and actor , soon moving to Los Angeles to pursue his newfound calling . Williams is cousin to Barenaked Ladies
keyboardist Kevin Hearn , and together they have a hobby band called The Cousins . Career ( edit ) Williams is known for his movie roles , which include Dumb
and Dumber , Freddy Got Fingered , There 's Something About Mary , Half Baked , RocketMan , Sorority Boys , Down Periscope , and Employee of The Month .
Williams starred as the security guard in the music video for the 2001 Barenaked Ladies song `` Falling for the First Time '' . He has performed his stand - up
comedy routines on Late Night with David Letterman , The Tonight Show with Jay Leno , Late Night with Conan O'Brien , HBO , Comedy Central and at comedy clubs
throughout the country . His improvisational skills led to him winning the award for ' Best Improviser ' on an episode of NBC 's prime time series Thank God You
're Here in 2007 .
</item 19>

<item 20>
California Highway Patrol
`` I was upset there were n't four or five more rounds in there . After that , I ran and jumped in a ditch . The dumbest thing is , I still had the service
revolver in my hand . I was afraid when more police came they 'd think I was one of the gunman . So I put it behind me and said , ' They went that way . ' ''
Suspects Jack Twinning and Bobby Davis escaped , later abandoned their vehicle and then split up . For nine hours , officers blanketed the area searching for
the killers . Twinning broke into a house and briefly held a man hostage . Officers used tear gas before storming the house , but Twinning committed suicide
with the shotgun he stole from Frago . Davis was captured , stood trial and convicted on four counts of murder . He was sentenced to death , but in 1972 , the
California Supreme Court declared the death penalty to be cruel and unusual punishment and in 1973 , the court commuted his sentence to life in prison .
</item 20>
=== END ITEM id=6c60a97ccfcf6aa8 ===

=== ITEM id=e2ee08f4d32d0708 ===
Gold sentences and facts:
Sentence 0:  It is common across temperate and subtropical parts of Eurasia, northern Africa, and the Americas, as well as naturalized in Australia and on various islands.
  Fact 0.0: The described species is common across temperate parts of Eurasia, northern Africa, and the Americas.
  Fact 0.1: The described species is common across subtropical parts of Eurasia, northern Africa, and the Americas.
  Fact 0.2: The described species is naturalized in Australia.
  Fact 0.3: The described species is naturalized on various islands.
Sentence 1: Echeveria is a large genus of flowering plants in the Crassulaceae family, native to semi-desert areas of Central America, Mexico and northwestern South America.
  Fact 1.0: Echeveria is a large genus of flowering plants.
  Fact 1.1: Echeveria is in the Crassulaceae family.
  Fact 1.2: Echeveria is native to semi-desert areas of Central America.
  Fact 1.3: Echeveria is native to semi-desert areas of Mexico.
  Fact 1.4: Echeveria is native to semi-desert areas of northwestern South America.

Retrieved items:
<item 1>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 1>

<item 2>
Echeveria elegans
Echeveria elegans (Mexican snow ball, Mexican gem, white Mexican rose) is a species of flowering plant in the Crassulaceae family, native to semi-desert
habitats in Mexico.
</item 2>

<item 3>
Butea
Butea is a genus of flowering plants belonging to the pea family, Fabaceae.

 It is sometimes considered to have only two species, "B. monosperma" and "B. superba", or is expanded to include four or five species.
</item 3>

<item 4>
Yucca
Yucca is a genus of perennial shrubs and trees in the family Asparagaceae, subfamily Agavoideae.

 Its 40-50 species are notable for their rosettes of evergreen, tough, sword-shaped leaves and large terminal panicles of white or whitish flowers.

 They are native to the hot and dry (arid) parts of the Americas and the Caribbean.

 Early reports of the species were confused with the cassava ("Manihot esculenta").

 Consequently, Linnaeus mistakenly derived the generic name from the Taíno word for the latter, "yuca" (spelled with a single "c").

 It is commonly found growing in rural graveyards and when in bloom the cluster of (usually pale) flowers on a thin stalk appear as floating apparitions.
</item 4>

<item 5>
Agastache urticifolia
Agastache urticifolia is a species of flowering plant in the mint family known by the common name nettleleaf giant hyssop or horse mint.

 It is native to western North America from British Columbia to California to Colorado, where it grows in many habitat types.

 This is an aromatic perennial herb growing an erect stem with widely spaced leaves, each lance-shaped to nearly triangular and toothed.

 The leaves are up to 8 centimeters long and 7 wide.

 The inflorescence is a dense spike of many flowers.

 Each flower has long sepals tipped with bright purple and tubular corollas in shades of pink and purple.

 The fruit is a light brown, fuzzy nutlet about 2 millimeters long.

 The plant was used medicinally by several Native American groups, especially the leaves.
</item 5>

<item 6>
Echeveria
Echeveria is a large genus of flowering plants in the Crassulaceae family, native to semi-desert areas of Central America, Mexico and northwestern South
America.
</item 6>

<item 7>
Stephanocereus
Stephanocereus is genus of cactus from Brazil, related to "Arrojadoa".

 This genus was monotypic until "Pilosocereus luetzelburgii" was included here, resulting in the combination "Stephanocereus luetzelburgii".
</item 7>

<item 8>
Eriogonum heracleoides
Eriogonum heracleoides (common names parsnipflower buckwheat, whorled buckwheat, and Wyeth buckwheat) has many flowering clusters that are cream or off-white in
color.

 Its usual habitat is rocky areas such as sagebrush deserts and Ponderosa pine forests.

 Parsnipflower buckwheat is in the genus "Eriogonum" and the family Polygonaceae which is a family of plants known as the "knotweed family".

 It inhabits much of the western part of the United States.
</item 8>

<item 9>
Cassiope
Cassiope is a genus of 9-12 small shrubby species in the family Ericaceae.

 They are native to the Arctic and north temperate montane regions.

 The genus is named after Cassiopeia of Greek mythology.

 Common names, shared with several other similar related genera, include heather and heath.

 They have scale-like leaves lying against the stems, and produce solitary bell-shaped flowers in late spring.

 Though hardy, flowers can be damaged by late frosts.
</item 9>

<item 10>
Huernia
The genus Huernia (family Apocynaceae, subfamily Asclepiadoideae) consists of stem succulents from Eastern and Southern Africa, first described as a genus in
1810.

 The flowers are five-lobed, usually somewhat more funnel- or bell-shaped than in the closely related genus "Stapelia", and often striped vividly in contrasting
colours or tones, some glossy, others matt and wrinkled depending on the species concerned.

 To pollinate, the flowers attract flies by emitting a scent similar to that of carrion.

 The genus is considered close to the genera "Stapelia" and "Hoodia".

 The name is in honour of Justin Heurnius (1587–1652) a Dutch missionary who is reputed to have been the first collector of South African Cape plants.

 His name was actually mis-spelt by the collector.
</item 10>

<item 11>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 11>

<item 12>
Eryngium
Eryngium is a genus of flowering plants in the family Apiaceae.

 There are about 250 species.

 The genus has a cosmopolitan distribution, with the center of diversity in South America.

 Common names include eryngo and amethyst sea holly (though the genus is not related to the true hollies, "Ilex").
</item 12>

<item 13>
Ammocharis
Ammocharis is a small genus from sub-Saharan Africa, in the Amaryllidaceae family (subfamily Amaryllidoideae) which includes 7 species distributed in Africa.

 The plant grows as a succulent, above-ground bulb, preferring seasonally wet, hot, sandy soils and full sun.
</item 13>

<item 14>
Echeveria setosa
Echeveria setosa, the Mexican fire cracker, is a species of flowering plant in the Crassulaceae family, native to semi-desert areas of Mexico and common
throughout Puebla.
</item 14>

<item 15>
Abrus
Abrus is a genus of flowering plants in the pea family, Fabaceae and the only genus found in the tribe Abreae.

 It contains, 13–18 species, but is best known for a single species, Jequirity ("A. precatorius").

 The highly toxic seeds of that species are used to make jewellery.
</item 15>

<item 16>
Alopecurus
Alopecurus, or foxtail grass, is a common and widespread genus of plants in the grass family.

 It is common across temperate and subtropical parts of Eurasia, northern Africa, and the Americas, as well as naturalized in Australia and on various islands.
</item 16>

<item 17>
Aloinopsis
Aloinopsis is a genus of ice plants from South Africa.
</item 17>

<item 18>
Eriogonum
Eriogonum is the scientific name for a genus of flowering plants in the family Polygonaceae.

 The genus is found in North America and is known as wild buckwheat.

 This is a highly species-rich genus, and indications are that active speciation is continuing.

 It includes some common wildflowers such as the California buckwheat ("Eriogonum fasciculatum").
</item 18>

<item 19>
Yucca aloifolia
Yucca aloifolia is the type species for the genus Yucca.

 Common names include aloe yucca, dagger plant, and Spanish bayonet.

 It grows in sandy soils, especially on sand dunes along the coast.

 "Yucca aloifolia" is native to the Atlantic and Gulf Coasts of the United States from southern Virginia south to Florida and west to the Texas Gulf Coast, to
Mexico along the Yucatán coast, and to Bermuda, and parts of the Caribbean.

 Normally Yucca aloifolia is grown in USDA zones 8 through 11.

 Yucca aloifolia is a popular landscape plant in beach areas along the lower East Coast from Virginia to Florida.
</item 19>

<item 20>
Psychopsis
Psychopsis, abbreviated Psychp in horticultural trade, is a genus of 5 known species of orchids native to northern South America, Central America and Trinidad.

 It was formerly included in the massively paraphyletic "wastebin genus" "Oncidium".

 The genus as a whole is commonly called butterfly orchids, but some species of other orchid genera are also called thus.
</item 20>
=== END ITEM id=e2ee08f4d32d0708 ===

=== ITEM id=194402643480a4db ===
Gold sentences and facts:
Sentence 0: The story of Shakespeare 's Hamlet was derived from the legend of Amleth , preserved by 13th - century chronicler Saxo Grammaticus in his Gesta Danorum , as subsequently retold by the 16th - century scholar François de Belleforest . Shakespeare may also have drawn on an earlier Elizabethan play known today as the Ur - Hamlet , though some scholars believe he himself wrote the Ur - Hamlet , later revising it to create the version of Hamlet we now have . He almost certainly wrote his version of the title role for his fellow actor , Richard Burbage , the leading tragedian of Shakespeare 's time . In the 400 years since its inception , the role has been performed by numerous highly acclaimed actors in each successive century .
  Fact 0.0: The story of Shakespeare's Hamlet was derived from the legend of Amleth.
  Fact 0.1: The legend of Amleth was preserved by the 13th-century chronicler Saxo Grammaticus in his Gesta Danorum.
  Fact 0.2: The legend of Amleth was subsequently retold by the 16th-century scholar François de Belleforest.
  Fact 0.3: Shakespeare may also have drawn on an earlier Elizabethan play known today as the Ur-Hamlet.
  Fact 0.4: Some scholars believe Shakespeare himself wrote the Ur-Hamlet and later revised it to create the version of Hamlet we have today.
  Fact 0.5: Shakespeare almost certainly wrote his version of the title role for his fellow actor Richard Burbage.
  Fact 0.6: Richard Burbage was the leading tragedian of Shakespeare's time.
  Fact 0.7: In the 400 years since the role of Hamlet was created, it has been performed by numerous highly acclaimed actors.
  Fact 0.8: The role of Hamlet has been performed by highly acclaimed actors in each successive century for 400 years.

Retrieved items:
<item 1>
Hamlet
( father ) Mary Arden ( mother ) Gilbert Shakespeare ( brother ) Joan Shakespeare ( sister ) Edmund Shakespeare ( brother ) Richard Shakespeare ( grandfather )
John Hall ( son - in - law ) Thomas Quiney ( son - in - law ) Thomas Nash ( grandson - in - law ) * Shakespeare and other authors Lost William Shakespeare 's
Hamlet Characters Hamlet Claudius Gertrude Ghost Polonius Laertes Ophelia Horatio Rosencrantz and Guildenstern Fortinbras The Gravediggers Yorick Soliloquies ``
To be , or not to be '' `` Mortal coil '' `` What a piece of work is a man '' `` Speak the speech '' Words and phrases `` The lady doth protest too much ,
methinks '' `` Thy name is '' `` Primrose path '' Terminology Dumbshow Induction Quiddity Substitution Sources Criticism Legend of Hamlet The Spanish Tragedy Ur
- Hamlet Critical approaches Bibliographies Horwendill Saxo Grammaticus House of Gonzaga Damon and Pythias Influence Common phrases from Hamlet Hamlet in
popular culture References to Ophelia Language of flowers Human skull symbolism Performances Moscow Art Theatre ( 1911 -- 1912 )
</item 1>

<item 2>
Hamlet
Jr. , in the American Company 's production in Philadelphia in 1759 . David Garrick 's iconic hand gesture expresses Hamlet 's shock at the first sight of the
ghost ( artist : unknown ) . John Philip Kemble made his Drury Lane debut as Hamlet in 1783 . His performance was said to be 20 minutes longer than anyone else
's , and his lengthy pauses provoked the suggestion by Richard Brinsley Sheridan that `` music should be played between the words '' . Sarah Siddons was the
first actress known to play Hamlet ; many women have since played him as a breeches role , to great acclaim . In 1748 , Alexander Sumarokov wrote a Russian
adaptation that focused on Prince Hamlet as the embodiment of an opposition to Claudius 's tyranny -- a treatment that would recur in Eastern European versions
into the 20th century . In the years following America 's independence , Thomas Apthorpe Cooper , the young nation 's leading tragedian , performed Hamlet among
other plays at the Chestnut Street Theatre in Philadelphia , and at the Park Theatre in New York .
</item 2>

<item 3>
Hamlet
Firm evidence for specific early performances of the play is scant . What is known is that the crew of the ship Red Dragon , anchored off Sierra Leone ,
performed Hamlet in September 1607 ; that the play toured in Germany within five years of Shakespeare 's death ; and that it was performed before James I in
1619 and Charles I in 1637 . Oxford editor George Hibbard argues that , since the contemporary literature contains many allusions and references to Hamlet (
only Falstaff is mentioned more , from Shakespeare ) , the play was surely performed with a frequency that the historical record misses . All theatres were
closed down by the Puritan government during the Interregnum . Even during this time , however , playlets known as drolls were often performed illegally ,
including one called The Grave - Makers based on Act 5 , Scene 1 of Hamlet . Restoration and 18th century ( edit ) Title page and frontispiece for Hamlet ,
Prince of Denmark : A Tragedy . As it is now acted at the Theatres - Royal in Drury - Lane and Covent - Garden . London , 1776 The play was revived early in the
Restoration .
</item 3>

<item 4>
Hamlet
London , 1776 The play was revived early in the Restoration . When the existing stock of pre-civil war plays was divided between the two newly created patent
theatre companies , Hamlet was the only Shakespearean favourite that Sir William Davenant 's Duke 's Company secured . It became the first of Shakespeare 's
plays to be presented with movable flats painted with generic scenery behind the proscenium arch of Lincoln 's Inn Fields Theatre . This new stage convention
highlighted the frequency with which Shakespeare shifts dramatic location , encouraging the recurrent criticism of his failure to maintain unity of place . In
the title role , Davenant cast Thomas Betterton , who continued to play the Dane until he was 74 . David Garrick at Drury Lane produced a version that adapted
Shakespeare heavily ; he declared : `` I had sworn I would not leave the stage till I had rescued that noble play from all the rubbish of the fifth act . I have
brought it forth without the grave - digger 's trick , Osrick , & the fencing match '' . The first actor known to have played Hamlet in North America is Lewis
Hallam . Jr.
</item 4>

<item 5>
Hamlet
Hamlet - wikipedia Hamlet Jump to : navigation , search This article is about the play by William Shakespeare . For other uses , see Hamlet ( disambiguation ) .
The American actor Edwin Booth as Hamlet , ca . 1870 The Tragedy of Hamlet , Prince of Denmark , often shortened to Hamlet ( / ˈhæmlɪt / ) , is a tragedy
written by William Shakespeare at an uncertain date between 1599 and 1602 . Set in Denmark , the play dramatises the revenge Prince Hamlet is called to wreak
upon his uncle , Claudius , by the ghost of Hamlet 's father , King Hamlet . Claudius had murdered his own brother and seized the throne , also marrying his
deceased brother 's widow . Hamlet is Shakespeare 's longest play , and is considered among the most powerful and influential works of world literature , with a
story capable of `` seemingly endless retelling and adaptation by others '' .
</item 5>

<item 6>
Hamlet
It was probably one of Shakespeare 's most popular works during his lifetime , and still ranks among his most performed , topping the performance list of the
Royal Shakespeare Company and its predecessors in Stratford - upon - Avon since 1879 . It has inspired many other writers -- from Johann Wolfgang von Goethe and
Charles Dickens to James Joyce and Iris Murdoch -- and has been described as `` the world 's most filmed story after Cinderella '' . The story of Shakespeare 's
Hamlet was derived from the legend of Amleth , preserved by 13th - century chronicler Saxo Grammaticus in his Gesta Danorum , as subsequently retold by the 16th
- century scholar François de Belleforest . Shakespeare may also have drawn on an earlier Elizabethan play known today as the Ur - Hamlet , though some scholars
believe he himself wrote the Ur - Hamlet , later revising it to create the version of Hamlet we now have . He almost certainly wrote his version of the title
role for his fellow actor , Richard Burbage , the leading tragedian of Shakespeare 's time .
</item 6>

<item 7>
Hamlet
In stark contrast to earlier opulence , William Poel 's 1881 production of the Q1 text was an early attempt at reconstructing the Elizabethan theatre 's
austerity ; his only backdrop was a set of red curtains . Sarah Bernhardt played the prince in her popular 1899 London production . In contrast to the ``
effeminate '' view of the central character that usually accompanied a female casting , she described her character as `` manly and resolute , but nonetheless
thoughtful ... ( he ) thinks before he acts , a trait indicative of great strength and great spiritual power '' . In France , Charles Kemble initiated an
enthusiasm for Shakespeare ; and leading members of the Romantic movement such as Victor Hugo and Alexandre Dumas saw his 1827 Paris performance of Hamlet ,
particularly admiring the madness of Harriet Smithson 's Ophelia . In Germany , Hamlet had become so assimilated by the mid-19th century that Ferdinand
Freiligrath declared that `` Germany is Hamlet '' . From the 1850s , the Parsi theatre tradition in India transformed Hamlet into folk performances , with
dozens of songs added .
</item 7>

<item 8>
Hamlet
Jenkins suggests that any personal satire may be found in the name `` Polonius '' , which might point to a Polish or Polonian connection . G.R. Hibbard
hypothesised that differences in names ( Corambis / Polonius : Montano / Raynoldo ) between the First Quarto and other editions might reflect a desire not to
offend scholars at Oxford University . Date ( edit ) John Barrymore as Hamlet ( 1922 ) `` Any dating of Hamlet must be tentative '' , cautions the New Cambridge
editor , Phillip Edwards . The earliest date estimate relies on Hamlet 's frequent allusions to Shakespeare 's Julius Caesar , itself dated to mid-1599 . The
latest date estimate is based on an entry , of 26 July 1602 , in the Register of the Stationers ' Company , indicating that Hamlet was `` latelie Acted by the
Lo : Chamberleyne his servantes '' . In 1598 , Francis Meres published his Palladis Tamia , a survey of English literature from Chaucer to its present day ,
within which twelve of Shakespeare 's plays are named .
</item 8>

<item 9>
Hamlet
He is dethroned by the spectre of an actor , and we shall never be able to keep the usurper out of our dreams . Maurice Maeterlinck in La Jeune Belgique ( 1890
) . Shakespeare 's day to the Interregnum ( edit ) Shakespeare almost certainly wrote the role of Hamlet for Richard Burbage . He was the chief tragedian of the
Lord Chamberlain 's Men , with a capacious memory for lines and a wide emotional range . Judging by the number of reprints , Hamlet appears to have been
Shakespeare 's fourth most popular play during his lifetime -- only Henry IV Part 1 , Richard III and Pericles eclipsed it . Shakespeare provides no clear
indication of when his play is set ; however , as Elizabethan actors performed at the Globe in contemporary dress on minimal sets , this would not have affected
the staging . Firm evidence for specific early performances of the play is scant .
</item 9>

<item 10>
Hamlet
In the 400 years since its inception , the role has been performed by numerous highly acclaimed actors in each successive century . Three different early
versions of the play are extant : the First Quarto ( Q1 , 1603 ) ; the Second Quarto ( Q2 , 1604 ) ; and the First Folio ( F1 , 1623 ) . Each version includes
lines and entire scenes missing from the others . The play 's structure and depth of characterisation have inspired much critical scrutiny . One such example is
the centuries - old debate about Hamlet 's hesitation to kill his uncle , which some see as merely a plot device to prolong the action , but which others argue
is a dramatisation of the complex philosophical and ethical issues that surround cold - blooded murder , calculated revenge , and thwarted desire . More
recently , psychoanalytic critics have examined Hamlet 's unconscious desires , while feminist critics have re-evaluated and attempted to rehabilitate the often
maligned characters of Ophelia and Gertrude . Contents ( hide ) 1 Characters 2 Plot 2.1 Act I 2.2 Act II 2.3 Act III 2.
</item 10>
=== END ITEM id=194402643480a4db ===
