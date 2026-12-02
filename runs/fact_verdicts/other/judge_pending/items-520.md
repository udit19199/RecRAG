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

=== ITEM id=3845090f71a74707 ===
Gold sentences and facts:
Sentence 0: Eat to Live: The Amazing Nutrient-Rich Program for Fast and Sustained Weight Loss is a book written in 2003 by Dr. Joel Fuhrman, which he revised in 2011.
  Fact 0.0: Eat to Live is a book.
  Fact 0.1: The full title of Eat to Live is 'Eat to Live: The Amazing Nutrient-Rich Program for Fast and Sustained Weight Loss'.
  Fact 0.2: Eat to Live was written in 2003.
  Fact 0.3: Eat to Live was written by Dr. Joel Fuhrman.
  Fact 0.4: Dr. Joel Fuhrman revised Eat to Live in 2011.
Sentence 1: Joel Fuhrman (born December 2, 1953) is an American celebrity doctor who advocates what he calls a micronutrient-rich diet.
  Fact 1.0: Joel Fuhrman was born on December 2, 1953.
  Fact 1.1: Joel Fuhrman is American.
  Fact 1.2: Joel Fuhrman is a celebrity doctor.
  Fact 1.3: Joel Fuhrman advocates a diet that he calls a micronutrient-rich diet.

Retrieved items:
<item 1>
Jeff, One Lonely Guy
Jeff, One Lonely Guy is a 2012 nonfiction book by Jeff Ragsdale.

 It was published on March 20, 2012 by New Harvest.

 Dave Eggers selected the book for inclusion in The Best American Nonrequired Reading 2012, and it was a GQ 2012 "Book of the Year".

 In 2014 Amitava Kumar included portions of "Jeff, One Lonely Guy" in his newly released book, "A Matter of Rats: A Short Biography of Patna".

 Kumar previously interviewed Ragsdale and wrote about him in "The New York Times".
</item 1>

<item 2>
Eat Smart, Move More, Weigh Less
Eat Smart, Move More, Weigh Less is a 15-week adult weight management program that uses strategies based on evidence for weight loss and/or weight maintenance.

 The Eat Smart Move More Weigh Less classes focus on the 12 evidence-based eating and physical activity behaviors for weight management.

 The program does not provide a prescriptive diet plan, it teaches small lifetime changes.

 The program teaches mindfulness as a strategy to become more aware of eating and physical activity.

 Eat Smart, Move More, Weigh Less includes methods for planning and tracking healthy eating and physical activity behaviors.

 In 2007, Eat Smart, Move More, Weigh Less curriculum was developed by a writing team from NC State University and NC Division of Public Health.

 A complete listing of authors and their respective affiliations can be found on the program website.

 The 15-lesson curriculum was peer reviewed by state and local nutrition and physical activity professionals, representatives from the medical community, and a
CDC project officer.
</item 2>

<item 3>
Weight Wins
Weight Wins is a UK weight loss business which has developed and commercialised the concept of personal contracts for weight loss.

 The company has attracted attention from UK and international media for its ‘Pounds for Pounds’ weight loss programme and for operating the first trial by the
UK’s National Health Service (NHS) of a weight loss incentive programme.
</item 3>

<item 4>
Elizabeth Austin (writer)
Elizabeth Austin (born 1958) is an American writer living in Oak Park, Illinois.

 Austin has lived in the Midwestern United States all her life.

 She began her journalism career at the now-defunct City News Bureau of Chicago and has written articles for national news magazines such as "Newsweek" and
"Time", in addition to a wide range of other national and regional publications, such as "People", and the "Chicago Tribune".

 She has also written for "The Washington Monthly, Ladies Home Journal, Good Housekeeping, Self", and "Shape".

 She has often written about medicine and health care.

 Austin also has been heard on WBEZ, the National Public Radio station in Chicago, as well as the BBC in the UK and Scotland.

 She has appeared on the Today Show and on ITV in Europe.
</item 4>

<item 5>
Joel Fuhrman
Joel Fuhrman (born December 2, 1953) is an American celebrity doctor who advocates what he calls a micronutrient-rich diet.
</item 5>

<item 6>
Management of obesity
Management of obesity can include lifestyle changes, medications, or surgery.

 The main treatment for obesity consists of dieting and physical exercise.

 Diet programs may produce weight loss over the short term, but maintaining this weight loss is frequently difficult and often requires making exercise and a
lower calorie diet a permanent part of an individual's lifestyle.

 Success rates of long-term weight loss maintenance with lifestyle changes are low, ranging from 2 to 20%.

 Dietary and lifestyle changes are effective in limiting excessive weight gain in pregnancy and improve outcomes for both the mother and the child.

 The National Institutes of Health recommend a weight loss goal of 5% to 10% of the person's current weight over six months.
</item 6>

<item 7>
Diet food
Diet food (or dietetic food) refers to any food or beverage whose recipe is altered to reduce fat, carbohydrates, and/or sugar in order to make it part of a
weight loss program or diet.

 Such foods are usually intended to assist in weight loss or a change in body type, although bodybuilding supplements are designed to aid in gaining weight or
muscle.
</item 7>

<item 8>
Michael Yessis
Michael Yessis is a teacher, sports performance trainer, biomechanist, and author.

 He earned a Ph.D. from the University of Southern California.

 He has done work translating, adapting, and implementing sports training methodology from the former Soviet Union, including work by Yuri Verkhoshansky,
Anatoliy Bondarchuk, and Vladimir Issurin, for over fifty years.

 Yessis has worked extensively with professional and amateur athletes, including Marv Marinovich, Evander Holyfield, Dianne DeNecochea, Jose Luiz Barbosa, and
others in over 50 years of active work.

 Yessis worked with the Los Angeles Rams and Los Angeles Raiders professional football teams, as well as Team USA Volleyball.

 Muscle & Fitness Magazine referred to Yessis as a “legendary biomechanist.”
</item 8>

<item 9>
Shape (magazine)
Shape is a monthly English language fitness magazine started by Weider Publications in 1981, founded by Christine MacIntyre (a pioneer in women's free weight
fitness) and became the number one women's fitness magazine.

 At that time, Weider Enterprises consisted primarily of the bodybuilding magazine "Muscle & Fitness".

 Joe Weider and Christine MacIntyre had differing views of how to present "Shape", Weider endorsing a less journalistic and more commercial approach to
articles, MacIntyre endorsing a more academic, doctor-based magazine.

 Weider also endorsed a sexier approach to editorial while MacIntyre endorsed a healthier look for women, eschewing sexiness in the models and the copy.

 MacIntyre largely won that battle, editing a magazine that required that every byline have an advanced medical degree, that cover models should look healthy
rather than sexy, and that sexist language be avoided.

 Christine MacIntyre was the editor-in-chief until her death in 1988.

 Tara Kraft is the current editor-in-chief.

 "Shape" found a readership based on that formula.
</item 9>

<item 10>
Erno S. Daniel
Erno S. Daniel M.D. Ph.D (Born December 15, 1946, Died February 21, 2015) is an internal medicine specialist and author.

 He is of Hungarian descent.

 He has practiced at the Sansum Clinic in Santa Barbara (formerly known as the Santa Barbara Medical Foundation Clinic) since 1978.

 Since that time, he has participated in teaching activities at Santa Barbara's Cottage Hospital, whose internal medicine residency training program is
affiliated with University of Southern California School of Medicine.

 Because of his activities, for a period of time Dr. Daniel held an appointment as Associate Clinical Professor of Medicine at USC.

 He also participated as a lecturer for the Introduction to Medicine course offered by the University of California at Santa Barbara.
</item 10>

<item 11>
Nedal Hussein
Oriental and Pacific Boxing Federation (OPBF) featherweight title against Hiroyuki Enoki, and Oriental and Pacific Boxing Federation (OPBF) super featherweight
title against Takashi Uchiyama, his professional fighting weight varied from 117+1/4 lb , i.e. bantamweight to 132+3/4 lb , i.e. lightweight.
</item 11>

<item 12>
Nedal Hussein
Nedal "Skinny" Hussein (born 1 December 1977) is an Australian professional bantam/super bantam/feather/super feather/Lightweight boxer of the 1990s and 2000s
who won the Australian super bantamweight title, Australian bantamweight title, International Boxing Federation (IBF) Pan Pacific featherweight title, World
Boxing Federation (WBF) featherweight title, World Boxing Union (WBU) super bantamweight title, World Boxing Organization (WBO) Asia Pacific super featherweight
title, International Boxing Federation (IBF) Pan Pacific super featherweight title, International Boxing Organization (IBO) Inter-Continental super
featherweight title, and Commonwealth super bantamweight title, and was a challenger for the World Boxing Council (WBC) International super bantamweight title
against Manny Pacquiao, World Boxing Council (WBC) super bantamweight title against Óscar Larios, World Boxing Organization (WBO) featherweight title against
Scott Harrison, Oriental and Pacific Boxing Federation (OPBF) featherweight title against Hiroyuki Enoki,
</item 12>

<item 13>
Very-low-calorie diet
Very low calorie diet (VLCD) is a diet with very or extremely low daily food energy consumption.

 It is defined as a diet of 800 kcal per day or less.

 VLCDs are formulated, nutritionally complete, liquid meals containing 800 kilocalories or less per day.

 VLCDs also contain the recommended daily requirements for vitamins, minerals, trace elements, fatty acids and protein.

 Carbohydrate may be entirely absent, or substituted for a portion of the protein; this choice has important metabolic effects.

 The VLCD products are usually a powder which is mixed with water or another low-food-energy liquid.

 The VLCD is prescribed on a case to case basis for rapid weight loss (about 1.5 to 2.5 kilograms or 3 to 5 pounds per week) in people with Body Mass Index of
30 and above.

 The health care provider can recommend the diet to a patient with a BMI between 27 and 30 if the medical complications the patient has due to being overweight
present serious health risks.

 It results in 4% more weight loss over the short term as compared to control.
</item 13>

<item 14>
Rochelle Buffenstein
Rochelle (Shelley) Buffenstein is a staff scientist at Calico, an Alphabet, Inc. funded research outfit investigating aging.

 Previously, she had been a professor of Physiology at theBarshop Institute for Longevity and Aging Studies at the University of Texas Health Science Center at
San Antonio.

 Her research focuses on comparative vertebrate physiology, energetics, cancer biology, and aging.

 She has worked with marsupials, mole-rats, tenrecs, bats, subterranean mammals, and primates.

 Her best known work involves exceptional aging -- specifically, why naked mole-rats live for so much longer than other rodents.

 Her lab has investigated theories of aging including oxidative damage theory, the advanced glycation end product theory, and the telomere theory.
</item 14>

<item 15>
Scarsdale diet
The Scarsdale diet is a fad diet designed for weight loss created in the 1970s by Herman Tarnower, named for the town in New York where he practiced cardiology,
described in the book "The Complete Scarsdale Medical Diet plus Dr. Tarnower's Lifetime Keep-Slim Program", which Tarnower wrote with an author of self-help
books, Sam Sinclair Baker.

 The diet carries potential health risks and does not instill the kind of healthy eating habits required for sustainable weight loss.
</item 15>

<item 16>
Diet in Hinduism
Diet in Hinduism varies with its diverse traditions.

 The ancient and medieval Hindu texts do not explicitly prohibit eating meat, but they do strongly recommend ahimsa—non-violence against all life forms
including animals.

 Many Hindus prefer a vegetarian or lacto-vegetarian lifestyle, and methods of food production that are in sync with nature, compassionate, and respectful of
other life forms as well as nature.
</item 16>

<item 17>
Eat to Live
Eat to Live: The Amazing Nutrient-Rich Program for Fast and Sustained Weight Loss is a book written in 2003 by Dr. Joel Fuhrman, which he revised in 2011.

 The book offers a formula: health = nutrients / calories.
</item 17>

<item 18>
Sounds True
Sounds True is a multimedia publishing company founded in 1985 by Tami Simon, with the mission of disseminating spiritual wisdom.

 The company is based in Louisville, Colorado, near Boulder, Colorado.

 The company publishes over 800 spoken-word audio and music recordings, books, multimedia learning resources, and online educational programs from those
prominent in the fields of spirituality, psychology, health, and healing, including NY-Times bestselling authors Eckhart Tolle, Pema Chodron, Geneen Roth, Jon
Kabat-Zinn, Clarissa Pinkola Estés, Andrew Weil, Brené Brown, and Caroline Myss.

 The company organizes and hosts an annual event, dedicated to personal growth and spiritual transformation, called The Wake Up Festival, in August of each
year, in Estes Park, Colorado.
</item 18>

<item 19>
Judy Mazel
Judy Mazel (December 20, 1943 – October 12, 2007) was the American weight loss advocate and author of the ""The Beverly Hills Diet"", which became a 1981 best
seller and a nationwide diet craze.

 Judy Mazel was a devout practicing Jew and was raised in a conservative Ashkenazi Jewish home.
</item 19>

<item 20>
Weight loss
Weight loss, in the context of medicine, health, or physical fitness, refers to a reduction of the total body mass, due to a mean loss of fluid, body fat or
adipose tissue or lean mass, namely bone mineral deposits, muscle, tendon, and other connective tissue.

 Weight loss can either occur unintentionally due to malnourishment or an underlying disease or arise from a conscious effort to improve an actual or perceived
overweight or obese state.

 "Unexplained" weight loss that is not caused by reduction in calorific intake or exercise is called cachexia and may be a symptom of a serious medical
condition.

 Intentional weight loss is commonly referred to as slimming.
</item 20>
=== END ITEM id=3845090f71a74707 ===

=== ITEM id=af199e36169d2e64 ===
Gold sentences and facts:
Sentence 0: Sheila Carter is a fictional character from The Young and the Restless and The Bold and the Beautiful , American soap operas on the CBS network . Created by William J. Bell , the role was introduced in 1990 -- by Edward J. Scott -- under the portrayal of Kimberlin Brown , who portrayed the role for many intervals on both soaps until 2006 . That same year , Michelle Stafford took over the role , after Sheila had plastic surgery to look like Phyllis Summers . Brown returned to the role of Sheila on The Bold and the Beautiful , beginning on June 9 , 2017 .
  Fact 0.0: Sheila Carter is a fictional character from The Young and the Restless.
  Fact 0.1: Sheila Carter is a fictional character from The Bold and the Beautiful.
  Fact 0.2: The Young and the Restless and The Bold and the Beautiful are American soap operas on the CBS network.
  Fact 0.3: The character Sheila Carter was created by William J. Bell.
  Fact 0.4: The role of Sheila Carter was introduced in 1990.
  Fact 0.5: The role of Sheila Carter was introduced by Edward J. Scott.
  Fact 0.6: The role of Sheila Carter was introduced under the portrayal of Kimberlin Brown.
  Fact 0.7: Kimberlin Brown portrayed the role of Sheila Carter for many intervals on both soaps until 2006.
  Fact 0.8: In 2006, Michelle Stafford took over the role of Sheila Carter.
  Fact 0.9: Michelle Stafford took over the role after Sheila had plastic surgery to look like Phyllis Summers.
  Fact 0.10: Kimberlin Brown returned to the role of Sheila Carter on The Bold and the Beautiful.
  Fact 0.11: Kimberlin Brown's return to the role of Sheila Carter on The Bold and the Beautiful began on June 9, 2017.
Sentence 1: The role was portrayed by Kimberlin Brown for a total of 16 years . Her first run was on The Young and the Restless from May 1990 to May 20 , 1992 , when the character crossed over to The Bold and the Beautiful from May 21 , 1992 , to October 2 , 1998 , again from May 24 to November 5 , 2002 , and again finally from September 26 to October 10 , 2003 . Despite being a regular cast member on The Bold and the Beautiful , Brown returned to The Young and the Restless for several guest appearances beginning on October 27 , 1992 . Brown departed on November 5 , 1992 , and reappeared for one episode on December 23 , 1992 . She continued making appearance from January 7 to 14 , 1993 , February 19 , 1993 , to March 2 , 1993 , October 11 , 1993 , October 19 to 27 , 1993 , January 12 , 1994 , and February 28 , 1995 , until March 2 , 1995 .
  Fact 1.0: Kimberlin Brown portrayed Sheila Carter for a total of 16 years.
  Fact 1.1: Brown's first run as Sheila Carter was on The Young and the Restless from May 1990 to May 20, 1992.
  Fact 1.2: The character Sheila Carter crossed over to The Bold and the Beautiful from May 21, 1992, to October 2, 1998.
  Fact 1.3: The character Sheila Carter appeared on The Bold and the Beautiful again from May 24 to November 5, 2002.
  Fact 1.4: The character Sheila Carter appeared on The Bold and the Beautiful again finally from September 26 to October 10, 2003.
  Fact 1.5: Brown was a regular cast member on The Bold and the Beautiful.
  Fact 1.6: Despite being a regular cast member on The Bold and the Beautiful, Brown returned to The Young and the Restless for several guest appearances beginning on October 27, 1992.
  Fact 1.7: Brown departed from The Young and the Restless on November 5, 1992.
  Fact 1.8: Brown reappeared on The Young and the Restless for one episode on December 23, 1992.
  Fact 1.9: Brown continued making appearances from January 7 to 14, 1993.
  Fact 1.10: Brown made an appearance on February 19, 1993.
  Fact 1.11: Brown made appearances from February 19, 1993, to March 2, 1993.
  Fact 1.12: Brown made an appearance on October 11, 1993.
  Fact 1.13: Brown made appearances from October 19 to 27, 1993.
  Fact 1.14: Brown made an appearance on January 12, 1994.
  Fact 1.15: Brown made an appearance on February 28, 1995, until March 2, 1995.
Sentence 2: Sheila Carter Kimberlin Brown as Sheila Carter The Young and the Restless character Portrayed by Kimberlin Brown ( 1990 -- ) Michelle Stafford ( 2006 -- 07 ) Duration 1990 -- 98 2002 -- 03 2005 -- 07 2017 -- First appearance May 1990 Created by William J. Bell Introduced by Edward J. Scott ( 1990 , 1992 -- 95 ) Lee Phillip Bell ( 1992 ) Bradley Bell ( 2002 -- 03 ) John F. Smith ( 2005 ) Lynn Marie Latham and Josh Griffith ( 2006 ) Bradley Bell and Michael Minnis ( 2017 ) Crossover appearances The Bold and the Beautiful Classification Present ; regular Profile Other names Sheila Grainger Sheila Forrester Sheila Warwick Sybil Weller Sheila Lovejoy Brenda Harris Jennifer Mitchell Phyllis Newman Betsy Occupation Waitress Executive assistant Nurse Residence Los Angeles , California Michelle Stafford as Sheila Carter ( show ) Family Family Carter Mother Molly Carter Sisters Sarah Smythe Husband Scott Grainger , Sr. ( 1991 -- 92 ) Eric Forrester ( 1993 -- 95 ) James Warwick ( 1997 -- 98 ) Sons Ryder Callahan Daughters Mary Carter Warwick Diana Carter Daisy Carter Granddaughters Lucy Romalotti
  Fact 2.0: Sheila Carter is a character portrayed by Kimberlin Brown from 1990 onward.
  Fact 2.1: Sheila Carter is a character portrayed by Michelle Stafford from 2006 to 2007.
  Fact 2.2: The character Sheila Carter's duration on the soaps covers 1990-98, 2002-03, 2005-07 and 2017 onward.
  Fact 2.3: The character Sheila Carter first appeared in May 1990.
  Fact 2.4: The character Sheila Carter was created by William J. Bell.
  Fact 2.5: The character Sheila Carter was introduced by Edward J. Scott in 1990 and 1992-95.
  Fact 2.6: The character Sheila Carter was introduced by Lee Phillip Bell in 1992.
  Fact 2.7: The character Sheila Carter was introduced by Bradley Bell in 2002-03.
  Fact 2.8: The character Sheila Carter was introduced by John F. Smith in 2005.
  Fact 2.9: The character Sheila Carter was introduced by Lynn Marie Latham and Josh Griffith in 2006.
  Fact 2.10: The character Sheila Carter was introduced by Bradley Bell and Michael Minnis in 2017.
  Fact 2.11: The character Sheila Carter has crossover appearances on The Bold and the Beautiful.
  Fact 2.12: The character Sheila Carter is classified as present and regular.
  Fact 2.13: Sheila Carter's other names include Sheila Grainger, Sheila Forrester, Sheila Warwick, Sybil Weller, Sheila Lovejoy, Brenda Harris, Jennifer Mitchell, Phyllis Newman and Betsy.
  Fact 2.14: Sheila Carter's occupations include waitress, executive assistant and nurse.
  Fact 2.15: Sheila Carter's residence is Los Angeles, California.
  Fact 2.16: Sheila Carter's family is the Carter family.
  Fact 2.17: Sheila Carter's mother is Molly Carter.
  Fact 2.18: Sheila Carter's sister is Sarah Smythe.
  Fact 2.19: Sheila Carter's husband was Scott Grainger, Sr. from 1991 to 1992.
  Fact 2.20: Sheila Carter's husband was Eric Forrester from 1993 to 1995.
  Fact 2.21: Sheila Carter's husband was James Warwick from 1997 to 1998.
  Fact 2.22: Sheila Carter's son is Ryder Callahan.
  Fact 2.23: Sheila Carter's daughters are Mary Carter Warwick, Diana Carter and Daisy Carter.
  Fact 2.24: Sheila Carter's granddaughter is Lucy Romalotti.
  Fact 2.25: Michelle Stafford portrayed Sheila Carter on the show.

Retrieved items:
<item 1>
Sheila Carter
When asked where her alter - ego may be `` hiding out '' , Brown said : `` I am still getting healthy from my car accident . Right now , Sheila is hiding out in
North Carolina -- playing golf . But do n't worry : Sheila always comes back ! '' In June 2017 , Kimberlin Brown reprised her role as Sheila on The Bold and the
Beautiful . Executive producer Brad Bell announced Brown had been signed to a one - year deal with the serial . Development ( edit ) `` She seduced another
woman 's husband and stole their child ... but if you think that 's bold , hold on tight ... because the hand that rocked The Young and the Restless is now
rocking The Bold and the Beautiful . Sheila lives ... -- CBS promoting Kimberlin Brown 's crossover as Sheila On the topic of Sheila and Lauren 's `` cat fights
'' , Brown said : `` People like cat fights because we can get away with what you ca n't get away with in everyday life . You 're living vicariously through me
.
</item 1>

<item 2>
Sheila Carter
Sheila continues to insinuate herself into Eric 's life , faking a concussion after a catfight with Quinn to manipulate Eric into letting her stay in the
Forrester mansion . Sheila blackmails her ex-husband , James Warwick , into lying about the severity of her condition . Critical reception ( edit ) Sheila is
often considered to be one of the most popular villains in daytime . Kimberlin Brown was nominated for a Daytime Emmy in the role as Outstanding Supporting
Actress in 1993 . With the global success of The Bold and the Beautiful , Sheila is arguably the most recognisable soap opera villain in the world . References
( edit ) ^ Jump up to : `` About Y&R : Who 's Who in Los Angeles - Sheila Carter '' . SoapCental . Retrieved 16 September 2012 . ^ Jump up to : Kroll , Dan J. (
9 July 2005 ) . `` Y&R confirms the return of Kimberlin Brown '' . SoapCentral . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Friday
, 5th August 2005 '' . CBS.com .
</item 2>

<item 3>
Sheila Carter
. Daytime Confidential . Retrieved 16 September 2012 . ^ Jump up to : Kroll , Dan J. ( 30 November 2009 ) . `` Is Kimberlin Brown returning to The Young and the
Restless ? '' . SoapCentral . Retrieved 16 September 2012 . Jump up ^ Logan , Michael ( June 9 , 2017 ) . `` Kimberlin Brown Returns to The Bold and the
Beautiful as Supervillain Sheila Carter '' . TV Insider . United States : CBS Interactive . Retrieved June 10 , 2017 . Jump up ^ Logan , Michael ( June 19 ,
2017 ) . `` The Bold and the Beautiful : EP Bradley Bell Answers Our Burning Sheila Carter Questions '' . TV Insider . United States : TVGM Holdings LLC .
Retrieved June 19 , 2017 . Jump up ^ Kimberlin Brown ( 1992 ) . The Bold and the Beautiful May 1992 Promo Sheila . CBS Daytime . Retrieved 7 November 2012 .
Jump up ^ Kimberlin Brown ( 2008 ) .
</item 3>

<item 4>
Sheila Carter
She has also had conflicts with Stephanie Forrester , Maggie Forrester , Amber Moore , Taylor Hayes , Brooke Logan , Phyllis Summers and Quinn Fuller . Contents
( hide ) 1 Casting and creation 2 Development 3 Storylines 3.1 1990 -- 92 3.2 1992 -- 98 3.3 2002 -- 03 3.4 2005 -- 07 3.5 2010 , 2012 3.6 2017 -- 4 Critical
reception 5 References 6 External links Casting and creation ( edit ) The role was portrayed by Kimberlin Brown for a total of 16 years . Her first run was on
The Young and the Restless from May 1990 to May 20 , 1992 , when the character crossed over to The Bold and the Beautiful from May 21 , 1992 , to October 2 ,
1998 , again from May 24 to November 5 , 2002 , and again finally from September 26 to October 10 , 2003 .
</item 4>

<item 5>
Sheila Carter
( 1991 -- 92 ) Eric Forrester ( 1993 -- 95 ) James Warwick ( 1997 -- 98 ) Sons Ryder Callahan Daughters Mary Carter Warwick Diana Carter Daisy Carter
Granddaughters Lucy Romalotti Sheila Carter is a fictional character from The Young and the Restless and The Bold and the Beautiful , American soap operas on
the CBS network . Created by William J. Bell , the role was introduced in 1990 -- by Edward J. Scott -- under the portrayal of Kimberlin Brown , who portrayed
the role for many intervals on both soaps until 2006 . That same year , Michelle Stafford took over the role , after Sheila had plastic surgery to look like
Phyllis Summers . Brown returned to the role of Sheila on The Bold and the Beautiful , beginning on June 9 , 2017 . Sheila is known as a villain . A significant
portion of Sheila 's history on both soaps revolves around her long - running conflict with Lauren Fenmore , whom she has attempted to kill on multiple
occasions .
</item 5>

<item 6>
Sheila Carter
CBS.com . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Wednesday , 11th January 2006 '' . CBS.com . Retrieved 16 September 2012 .
Jump up ^ `` The Young and the Restless : Thursday , 28th December 2006 '' . CBS.com . Retrieved 16 September 2012 . Jump up ^ `` Michelle Stafford Playing
Sheila Carter on The Young and the Restless '' . She Knows Soaps . Retrieved 16 September 2012 . Jump up ^ Kimberlin Brown ( 2007 ) . KB Interview Nov 2007 .
KOUS News . Retrieved 16 September 2012 . Jump up ^ `` The Young and the Restless : Friday , 9th February 2007 '' . CBS.com . Retrieved 16 September 2012 . Jump
up ^ Kerr , Luke ( 28 August 2009 ) . `` Could Kimberlin Brown Return to B&B ? '' . Daytime Confidential . Retrieved 16 September 2012 .
</item 6>

<item 7>
Sheila Carter
Despite being a regular cast member on The Bold and the Beautiful , Brown returned to The Young and the Restless for several guest appearances beginning on
October 27 , 1992 . Brown departed on November 5 , 1992 , and reappeared for one episode on December 23 , 1992 . She continued making appearance from January 7
to 14 , 1993 , February 19 , 1993 , to March 2 , 1993 , October 11 , 1993 , October 19 to 27 , 1993 , January 12 , 1994 , and February 28 , 1995 , until March 2
, 1995 . In July 2005 , after a 10 - year absence from The Young and the Restless , it was announced that Brown was to reprise the role . At the time , Brown
had been appearing on ABC 's One Life to Live as Paige Miller , and Brown reportedly opted to leave the role when ABC was unable to match the financial terms of
a contract offered to her by CBS . She returned on August 5 , 2005 , and her run ended on January 11 , 2006 .
</item 7>

<item 8>
Sheila Carter
Jump up ^ Kimberlin Brown ( 2008 ) . Planet Soap - Sheila & Lauren on Catfights . TV Tropolis . Retrieved 16 September 2012 . ^ Jump up to : Kimberlin Brown (
2008 ) . Planet Soap - Soap Villains Part 1 . TV Tropolis . Retrieved 16 September 2012 . Jump up ^ `` Top 10 Soap Opera Villains of All Time '' .
soaps.about.com . Retrieved 25 August 2014 . Jump up ^ `` Soap opera slimeballs : The best villains '' . www.hlntv.com . Retrieved 25 August 2014 . External
links ( edit ) Sheila Carter biography at SoapCentral The Young and the Restless Cast Present cast members Past cast members Crew William J. Bell Lee Phillip
Bell Mal Young Families Newman Abbott Chancellor Barber / Winters Related articles Genoa City Storylines The Bold and the Beautiful Victor and Nikki Nick and
Sharon J.T.
</item 8>

<item 9>
Sheila Carter
However , that December , the character returned , though not portrayed by Brown , but by Michelle Stafford , who in addition portrayed Phyllis Summers . For
the reason of Brown not returning to the role , the actress said : `` I had a bad accident last year , and when they wanted me back in November , I really could
n't go at that time , and that 's why I came back looking like somebody else . '' Stafford only portrayed the role for two months until February 9 , 2007 , when
Sheila was shot by her longtime enemy Lauren Fenmore and presumed dead . In 2009 , reports speculated that Brown would reprise the role again on The Bold and
the Beautiful , which was followed by more rumors speculating a return to The Young and the Restless . `` I actually got a call from ( B&B head writer and
executive producer ) Brad Bell a while back asking if I 'd be interested in coming back , and I said , ' Sure ! ' The thing with daytime is that the storylines
are ( written ) so far in advance , you just never know when ( you might be needed ) , '' Brown said at the time .
</item 9>

<item 10>
Sheila Carter
Sheila Carter - Wikipedia Sheila Carter Jump to : navigation , search Sheila Carter Kimberlin Brown as Sheila Carter The Young and the Restless character
Portrayed by Kimberlin Brown ( 1990 -- ) Michelle Stafford ( 2006 -- 07 ) Duration 1990 -- 98 2002 -- 03 2005 -- 07 2017 -- First appearance May 1990 Created by
William J. Bell Introduced by Edward J. Scott ( 1990 , 1992 -- 95 ) Lee Phillip Bell ( 1992 ) Bradley Bell ( 2002 -- 03 ) John F. Smith ( 2005 ) Lynn Marie
Latham and Josh Griffith ( 2006 ) Bradley Bell and Michael Minnis ( 2017 ) Crossover appearances The Bold and the Beautiful Classification Present ; regular
Profile Other names Sheila Grainger Sheila Forrester Sheila Warwick Sybil Weller Sheila Lovejoy Brenda Harris Jennifer Mitchell Phyllis Newman Betsy Occupation
Waitress Executive assistant Nurse Residence Los Angeles , California Michelle Stafford as Sheila Carter ( show ) Family Family Carter Mother Molly Carter
Sisters Sarah Smythe Husband Scott Grainger , Sr.
</item 10>
=== END ITEM id=af199e36169d2e64 ===

=== ITEM id=8804cf16a92c12a6 ===
Gold sentences and facts:
Sentence 0: Rank Team Won Lost Tied Pct . First NFL Season Total Games Division Dallas Cowboys 493 367 6 . 573 1960 866 NFC East Green Bay Packers 730 553 37 . 567 1921 1,320 NFC North Chicago Bears 744 568 42 . 565 1920 1,354 NFC North Miami Dolphins 439 341 . 563 1966 784 AFC East 5 New England Patriots 476 383 9 . 554 1960 868 AFC East 6 New York Giants 684 572 33 . 543 1925 1,289 NFC East 7 Denver Broncos 465 393 10 . 541 1960 868 AFC West 8 Minnesota Vikings 457 387 10 . 541 1961 854 NFC North 9 Baltimore Ravens 181 154 . 540 336 AFC North 10 San Francisco 49ers 522 450 14 . 537 1950 986 NFC West 11 Indianapolis Colts 502 441 7 . 532 1953 950 AFC South 12 Oakland Raiders 456 401 11 . 532 1960 868 AFC West 13 Pittsburgh Steelers 601 535 20 . 529 1933 1,156 AFC North 14 Kansas City Chiefs 447 409 12 . 522 1960 868 AFC West 15 Washington Redskins 586 572 28 . 506 1932 1,186 NFC East 16 Seattle Seahawks 325 318 . 505 1976 644 NFC West 17 Cleveland Browns 462 466 10 . 498 1950 938 AFC North 18 Los Angeles Chargers 426 431 11 . 497 1960 868 AFC West 19 Los Angeles Rams 544 554 21 . 496 1937 1,119 NFC West 20 Carolina Panthers 172 179 . 490 1995 352 NFC South 21 Philadelphia Eagles 555 591 26 . 485 1933 1,172 NFC East 22 Tennessee Titans 413 449 6 . 479 1960 868 AFC South 23 Buffalo Bills 400 460 8 . 465 1960 868 AFC East 24 Detroit Lions 544 641 32 . 460 1930 1,217 NFC North 25 Cincinnati Bengals 344 408 . 458 1968 756 AFC North 26 New York Jets 392 468 8 . 456 1960 868 AFC East 27 New Orleans Saints 338 427 5 . 442 1967 770 NFC South 28 Houston Texans 106 134 0 . 442 2002 240 AFC South 29 Jacksonville Jaguars 155 197 0 . 440 1995 352 AFC South 30 Atlanta Falcons 341 437 6 . 439 1966 784 NFC South 31 Arizona Cardinals 542 732 40 . 428 1920 1,314 NFC West 32 Tampa Bay Buccaneers 250 393 . 389 1976 644 NFC South
  Fact 0.0: The table columns are rank, team, won, lost, tied, pct, first NFL season, total games, and division.
  Fact 0.1: The Dallas Cowboys won 493 games, lost 367, tied 6, had a pct of .573, had a first NFL season of 1960, played 866 total games, and are in the NFC East.
  Fact 0.2: The Green Bay Packers won 730 games, lost 553, tied 37, had a pct of .567, had a first NFL season of 1921, played 1,320 total games, and are in the NFC North.
  Fact 0.3: The Chicago Bears won 744 games, lost 568, tied 42, had a pct of .565, had a first NFL season of 1920, played 1,354 total games, and are in the NFC North.
  Fact 0.4: The Miami Dolphins won 439 games, lost 341, had a pct of .563, had a first NFL season of 1966, played 784 total games, and are in the AFC East.
  Fact 0.5: Rank 5 is the New England Patriots, who won 476 games, lost 383, tied 9, had a pct of .554, had a first NFL season of 1960, played 868 total games, and are in the AFC East.
  Fact 0.6: Rank 6 is the New York Giants, who won 684 games, lost 572, tied 33, had a pct of .543, had a first NFL season of 1925, played 1,289 total games, and are in the NFC East.
  Fact 0.7: Rank 7 is the Denver Broncos, who won 465 games, lost 393, tied 10, had a pct of .541, had a first NFL season of 1960, played 868 total games, and are in the AFC West.
  Fact 0.8: Rank 8 is the Minnesota Vikings, who won 457 games, lost 387, tied 10, had a pct of .541, had a first NFL season of 1961, played 854 total games, and are in the NFC North.
  Fact 0.9: Rank 9 is the Baltimore Ravens, who won 181 games, lost 154, had a pct of .540, played 336 total games, and are in the AFC North.
  Fact 0.10: Rank 10 is the San Francisco 49ers, who won 522 games, lost 450, tied 14, had a pct of .537, had a first NFL season of 1950, played 986 total games, and are in the NFC West.
  Fact 0.11: Rank 11 is the Indianapolis Colts, who won 502 games, lost 441, tied 7, had a pct of .532, had a first NFL season of 1953, played 950 total games, and are in the AFC South.
  Fact 0.12: Rank 12 is the Oakland Raiders, who won 456 games, lost 401, tied 11, had a pct of .532, had a first NFL season of 1960, played 868 total games, and are in the AFC West.
  Fact 0.13: Rank 13 is the Pittsburgh Steelers, who won 601 games, lost 535, tied 20, had a pct of .529, had a first NFL season of 1933, played 1,156 total games, and are in the AFC North.
  Fact 0.14: Rank 14 is the Kansas City Chiefs, who won 447 games, lost 409, tied 12, had a pct of .522, had a first NFL season of 1960, played 868 total games, and are in the AFC West.
  Fact 0.15: Rank 15 is the Washington Redskins, who won 586 games, lost 572, tied 28, had a pct of .506, had a first NFL season of 1932, played 1,186 total games, and are in the NFC East.
  Fact 0.16: Rank 16 is the Seattle Seahawks, who won 325 games, lost 318, had a pct of .505, had a first NFL season of 1976, played 644 total games, and are in the NFC West.
  Fact 0.17: Rank 17 is the Cleveland Browns, who won 462 games, lost 466, tied 10, had a pct of .498, had a first NFL season of 1950, played 938 total games, and are in the AFC North.
  Fact 0.18: Rank 18 is the Los Angeles Chargers, who won 426 games, lost 431, tied 11, had a pct of .497, had a first NFL season of 1960, played 868 total games, and are in the AFC West.
  Fact 0.19: Rank 19 is the Los Angeles Rams, who won 544 games, lost 554, tied 21, had a pct of .496, had a first NFL season of 1937, played 1,119 total games, and are in the NFC West.
  Fact 0.20: Rank 20 is the Carolina Panthers, who won 172 games, lost 179, had a pct of .490, had a first NFL season of 1995, played 352 total games, and are in the NFC South.
  Fact 0.21: Rank 21 is the Philadelphia Eagles, who won 555 games, lost 591, tied 26, had a pct of .485, had a first NFL season of 1933, played 1,172 total games, and are in the NFC East.
  Fact 0.22: Rank 22 is the Tennessee Titans, who won 413 games, lost 449, tied 6, had a pct of .479, had a first NFL season of 1960, played 868 total games, and are in the AFC South.
  Fact 0.23: Rank 23 is the Buffalo Bills, who won 400 games, lost 460, tied 8, had a pct of .465, had a first NFL season of 1960, played 868 total games, and are in the AFC East.
  Fact 0.24: Rank 24 is the Detroit Lions, who won 544 games, lost 641, tied 32, had a pct of .460, had a first NFL season of 1930, played 1,217 total games, and are in the NFC North.
  Fact 0.25: Rank 25 is the Cincinnati Bengals, who won 344 games, lost 408, had a pct of .458, had a first NFL season of 1968, played 756 total games, and are in the AFC North.
  Fact 0.26: Rank 26 is the New York Jets, who won 392 games, lost 468, tied 8, had a pct of .456, had a first NFL season of 1960, played 868 total games, and are in the AFC East.
  Fact 0.27: Rank 27 is the New Orleans Saints, who won 338 games, lost 427, tied 5, had a pct of .442, had a first NFL season of 1967, played 770 total games, and are in the NFC South.
  Fact 0.28: Rank 28 is the Houston Texans, who won 106 games, lost 134, tied 0, had a pct of .442, had a first NFL season of 2002, played 240 total games, and are in the AFC South.
  Fact 0.29: Rank 29 is the Jacksonville Jaguars, who won 155 games, lost 197, tied 0, had a pct of .440, had a first NFL season of 1995, played 352 total games, and are in the AFC South.
  Fact 0.30: Rank 30 is the Atlanta Falcons, who won 341 games, lost 437, tied 6, had a pct of .439, had a first NFL season of 1966, played 784 total games, and are in the NFC South.
  Fact 0.31: Rank 31 is the Arizona Cardinals, who won 542 games, lost 732, tied 40, had a pct of .428, had a first NFL season of 1920, played 1,314 total games, and are in the NFC West.
  Fact 0.32: Rank 32 is the Tampa Bay Buccaneers, who won 250 games, lost 393, had a pct of .389, had a first NFL season of 1976, played 644 total games, and are in the NFC South.

Retrieved items:
<item 1>
Philadelphia Eagles
1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Championship seasons in bold Links
to related articles National Football League ( 2018 ) AFC East North South West Buffalo Bills Miami Dolphins New England Patriots New York Jets Baltimore Ravens
Cincinnati Bengals Cleveland Browns Pittsburgh Steelers Houston Texans Indianapolis Colts Jacksonville Jaguars Tennessee Titans Denver Broncos Kansas City
Chiefs Los Angeles Chargers Oakland Raiders NFC East North South West Dallas Cowboys New York Giants Philadelphia Eagles Washington Redskins Chicago Bears
Detroit Lions Green Bay Packers Minnesota Vikings Atlanta Falcons Carolina Panthers New Orleans Saints Tampa Bay Buccaneers Arizona Cardinals Los Angeles Rams
San Francisco 49ers Seattle Seahawks Seasons Seasons ( by team ) Preseason Hall of Fame Game American Bowl Regular season Kickoff game Monday Night Football
International Series London Toronto Bills Series List of games played outside the U.S. Thanksgiving games Christmas games Playoffs Streaks Droughts AFC
Championship NFC Championship Super Bowl champions quarterbacks Pro Bowl History League history Executive history Championship history Timeline Defunct
franchises Franchise
</item 1>

<item 2>
NFL win–loss records
Ties are registered as a half win and a half loss when calculating the win - loss record . Best win -- loss record in division Rank Team Won Lost Tied Pct .
First NFL Season Total Games Division Dallas Cowboys 493 367 6 . 573 1960 866 NFC East Green Bay Packers 730 553 37 . 567 1921 1,320 NFC North Chicago Bears 744
568 42 . 565 1920 1,354 NFC North Miami Dolphins 439 341 . 563 1966 784 AFC East 5 New England Patriots 476 383 9 . 554 1960 868 AFC East 6 New York Giants 684
572 33 . 543 1925 1,289 NFC East 7 Denver Broncos 465 393 10 . 541 1960 868 AFC West 8 Minnesota Vikings 457 387 10 . 541 1961 854 NFC North 9 Baltimore Ravens
181 154 . 540 336 AFC North 10 San Francisco 49ers 522 450 14 .
</item 2>

<item 3>
NFL win–loss records
355 2002 AFC North 30 Detroit Lions 20 7 13 . 350 2016 NFC North 31 Kansas City Chiefs 26 9 17 . 346 2016 AFC West 32 Cincinnati Bengals 19 5 14 . 263 2015 AFC
North Notes ( edit ) Jump up ^ For example , the Browns ' regular season win -- loss record does not include a 47 -- 4 -- 3 record compiled in the All - America
Football Conference from 1946 to 1949 , nor does their playoff record include the 5 -- 0 record compiled during the same period . Likewise , the 49ers ' AAFC
regular season win -- loss record of 38 -- 14 -- 2 , nor their 1 - 1 AAFC playoff record are officially counted Jump up ^ The Patriots played as the `` Boston
Patriots '' from 1960 -- 1970 , before adopting the `` New England Patriots '' name , which they have played under since the 1971 season . The team was also
briefly known as the `` Bay State Patriots '' prior to the 1971 season .
</item 3>

<item 4>
Super Bowl XXXVII
1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014
2015 2016 2017 Championship seasons in bold ( hide ) 2002 NFL season AFC East North South West East North South West NFC Buffalo Baltimore Houston Denver Dallas
Chicago Atlanta Arizona Miami Cincinnati Indianapolis Kansas City NY Giants Detroit Carolina St. Louis New England Cleveland Jacksonville Oakland Philadelphia
Green Bay New Orleans San Francisco NY Jets Pittsburgh Tennessee San Diego Washington Minnesota Tampa Bay Seattle 2002 NFL Draft NFL playoffs Pro Bowl Super
Bowl XXXVII National Football League Championship Games ( 1933 -- present ) NFL Championship Game ( 1933 -- 1969 ) 1933 1934 1935 1936 1937 1938 1939 1940 1941
1942 1943 1944 1945
</item 4>

<item 5>
List of National Football League records (individual)
Louis Cardinals vs. Pittsburgh Steelers ; September 24 , 1967 Starts ( edit ) First quarterback with 200 consecutive starts : Brett Favre Nov 29 , 2004 Wins (
edit ) First NFL quarterback to defeat 32 franchises : Brett Favre vs. Green Bay Packers ; Oct 5 , 2009 First NFL quarterback to defeat 31 franchises : Peyton
Manning @ Carolina Panthers ; Oct 28 , 2007 First NFL quarterback to defeat 30 franchises ( Browns and Ravens counted separately ) : John Elway vs. Miami
Dolphins ; Jan 9 , 1999 First NFL quarterback to defeat 28 franchises : Fran Tarkenton vs. Cincinnati Bengals ; Nov 13 , 1977 First NFL quarterback to reach 200
career wins ( regular season and postseason combined ) : Peyton Manning vs. Carolina Panthers ; February 7 , 2016 Longest play ( edit ) Longest non-scoring play
: 104 yards , Percy Harvin , Minnesota Vikings vs. Atlanta Falcons ; Nov 27 , 2011 and Ameer Abdullah , Detroit Lions vs.
</item 5>

<item 6>
List of National Football League records (individual)
Oakland Raiders NFC East North South West Dallas Cowboys New York Giants Philadelphia Eagles Washington Redskins Chicago Bears Detroit Lions Green Bay Packers
Minnesota Vikings Atlanta Falcons Carolina Panthers New Orleans Saints Tampa Bay Buccaneers Arizona Cardinals Los Angeles Rams San Francisco 49ers Seattle
Seahawks Seasons Seasons ( by team ) Preseason Hall of Fame Game American Bowl Regular season Kickoff game Monday Night Football International Series
Thanksgiving games Christmas games Playoffs Streaks Droughts AFC Championship NFC Championship Super Bowl champions quarterbacks Pro Bowl History League history
Executive history Championship history AFL Championship ( 1960 -- 1969 ) NFL Championship ( 1920 -- 1969 ) Playoff Bowl Other Owners Officials Properties
Stadiums ( chronology ) Timeline Defunct franchises Franchise moves and mergers Los Angeles team history Records individual team Super Bowl All time win -- loss
Last undefeated Awards All - Pro Numbers ( retired ) Hall of Fame Lore Nicknames AFL Merger International Foreign players London Toronto Bills Series List of
games played outside the U.S.
</item 6>

<item 7>
NFL win–loss records
ESPN . Retrieved October 17 , 2017 . National Football League ( 2017 ) AFC East North South West Buffalo Bills Miami Dolphins New England Patriots New York Jets
Baltimore Ravens Cincinnati Bengals Cleveland Browns Pittsburgh Steelers Houston Texans Indianapolis Colts Jacksonville Jaguars Tennessee Titans Denver Broncos
Kansas City Chiefs Los Angeles Chargers Oakland Raiders NFC East North South West Dallas Cowboys New York Giants Philadelphia Eagles Washington Redskins Chicago
Bears Detroit Lions Green Bay Packers Minnesota Vikings Atlanta Falcons Carolina Panthers New Orleans Saints Tampa Bay Buccaneers Arizona Cardinals Los Angeles
Rams San Francisco 49ers Seattle Seahawks Seasons Seasons ( by team ) Preseason Hall of Fame Game American Bowl Regular season Kickoff game Monday Night
Football International Series Thanksgiving games Christmas games Playoffs Streaks Droughts AFC Championship NFC Championship Super Bowl champions quarterbacks
Pro Bowl History League history Executive history Championship history AFL Championship ( 1960 -- 1969 ) NFL Championship ( 1920 -- 1969 ) Playoff Bowl Other
Owners Officials Properties Stadiums ( chronology ) Timeline Defunct franchises Franchise moves and mergers Los Angeles team history Records individual team
Super Bowl All time win -- loss Last undefeated Awards All - Pro Numbers ( retired ) Hall of Fame Lore Nicknames AFL Merger International Foreign players London
Toronto Bills Series List of games played outside the U.S.
</item 7>

<item 8>
NFL win–loss records
600 2013 NFC West 6 Oakland Raiders 44 25 19 . 568 2016 AFC West 7 Carolina Panthers 16 9 7 . 563 2015 NFC South 8 Dallas Cowboys 61 34 27 . 557 2016 NFC East 9
( tie ) Washington Redskins 42 23 19 . 548 2015 NFC East 9 ( tie ) Denver Broncos 42 23 19 . 548 2015 AFC West 11 Seattle Seahawks 31 16 15 . 516 2016 NFC West
12 New York Giants 49 24 25 . 490 2016 NFC East 13 Indianapolis Colts 45 22 23 . 489 2014 AFC South 14 Miami Dolphins 41 20 21 . 488 2016 AFC East 15 Chicago
Bears 35 17 18 . 486 NFC North 16 Buffalo Bills 29 14 15 . 483 1999 AFC East 17 New York Jets 25 12 13 . 480 AFC East 18 Philadelphia Eagles 40 19 21 .
</item 8>

<item 9>
List of National Football League records (individual)
Most career road losses , post-season , by a starting quarterback : 7 , Brett Favre , 1993 -- 2009 Most career home losses , post-season , by a starting
quarterback : 6 , Peyton Manning , 1999 -- 2016 . Most consecutive losses , post-season , by a starting quarterback : 4 , Y.A. Tittle , 1957 , 1961 -- 1963 ;
Warren Moon 1991 -- 1994 ; Andy Dalton 2011 -- 2014 Most consecutive road losses , post-season , by a starting quarterback : 6 , Dave Krieg , 1983 , 1984 , 1987
, 1992 -- 1994 Most consecutive road losses by a starting quarterback : 14 , Steve DeBerg , 1978 -- 1979 Most consecutive home losses by a starting quarterback
: 10 , Archie Manning , 1979 -- 1980 ; Chris Weinke , 2001 -- 2002 , 2006 Most road losses in a season , by a rookie starting quarterback : 8 , Peyton Manning ,
Indianapolis Colts 1998 ; Derek Carr , Oakland Raiders ,
</item 9>

<item 10>
NFL win–loss records
Jump up ^ The Colts played under the `` Baltimore Colts '' name from 1953 -- 1983 , before relocating to Indianapolis and adpoting their current `` Indianapolis
Colts '' name , which they have played under since the 1984 season . References ( edit ) Jump up ^ `` Franchise Encyclopedias '' . Pro Football Reference .
Sports - Reference . Retrieved January 14 , 2016 . Jump up ^ Brown , Daniel ; Emmons , Mark ( November 8 , 2011 ) . `` 49ers great Joe Perry and the stats that
do n't count '' . San Jose Mercury News . Retrieved January 14 , 2016 . Jump up ^ `` New England Patriots -- Team History '' . Pro Football Hall of Fame .
Retrieved October 17 , 2017 . Jump up ^ Dewdney , Mike ( February 21 , 2012 ) . `` The Rise and Fall of the Bay State Patriots '' . Chris Creamer 's Sports
Logos . Retrieved October 17 , 2017 .
</item 10>

<item 11>
NFL win–loss records
480 AFC East 18 Philadelphia Eagles 40 19 21 . 475 2013 NFC East 19 Jacksonville Jaguars 11 5 6 . 455 2007 AFC South 20 Los Angeles Rams 43 19 24 . 442 NFC West
21 ( tie ) Arizona Cardinals 16 7 9 . 438 2015 NFC West 21 ( tie ) New Orleans Saints 16 7 9 . 438 2013 NFC South 23 Houston Texans 7 . 429 2016 AFC South 24
Tennessee Titans 33 14 19 . 424 2008 AFC South 25 Atlanta Falcons 22 9 13 . 409 2016 NFC South 26 Minnesota Vikings 47 19 28 . 404 2015 NFC North 27 Tampa Bay
Buccaneers 15 6 9 . 400 2007 NFC South 28 Los Angeles Chargers 28 11 17 . 393 2013 AFC West 29 Cleveland Browns 31 11 20 . 355 2002 AFC North 30 Detroit Lions
20 7 13 .
</item 11>

<item 12>
List of National Football League records (individual)
Detroit Lions , 1992 -- 2010 Most wins against a single opponent , regular season ( and post season ) , on the road , by a starting quarterback : 14 , Tom Brady
, vs. Buffalo Bills , 2001 -- 2017 Most consecutive wins against a single opponent , regular season ( and post season ) , on the road , by a starting
quarterback : 11 , Brett Favre , Green Bay Packers vs. Chicago Bears , 1994 -- Jan. 2 , 2005 Fewest wins in a regular season by a starting quarterback who won
the Super Bowl : 0 , Doug Williams , Washington Redskins 1987 Oldest starting quarterback to win a playoff game : Tom Brady ( Jacksonville in the 2017 AFC
Finals ; 40 years 171 days ) . QB losses ( edit ) Note : These records are not listed in NFL Record and Fact Book Most career losses , regular season , by a
starting quarterback : 123 , Vinny Testaverde , 1987 -- 2007 Most career losses , post-season , by a starting quarterback : 13 , Peyton Manning , 1999 -- 2016 .
</item 12>

<item 13>
NFL win–loss records
NFL win -- loss records - wikipedia NFL win -- loss records Jump to : navigation , search It has been suggested that NFL standings since AFL -- NFL merger be
merged into this article . ( Discuss ) Proposed since October 2017 . The following is a list of win -- loss records for each of the 32 active National Football
League ( NFL ) teams . Contents ( hide ) 1 Regular season 2 Playoffs 3 Notes 4 References Regular season ( edit ) George Halas ( right ) of the Chicago Bears ,
who have recorded the most regular season wins . The following is a listing of all 32 current National Football League ( NFL ) teams ranked by their regular
season win -- loss record percentage , accurate as of the end of the 2016 NFL regular season . For teams that previously played in the All - America Football
Conference ( AAFC ) , their AAFC win - loss records are not included as the NFL does not officially count AAFC statistics despite the 1950 NFL -- AAFC merger .
However , for teams that played in the American Football League ( AFL ) , their AFL win - loss records are included and officially counted by the NFL .
</item 13>

<item 14>
List of National Football League records (individual)
Peyton Manning , Indianapolis Colts 1998 ; Derek Carr , Oakland Raiders , 2014 Most losses in a season , by a starting quarterback : 15 , Archie Manning , New
Orleans Saints , 1980 ; Jeff George , Indianapolis Colts , 1991 ; Deshone Kizer , Cleveland Browns , 2017 Most consecutive losses , by a rookie starting
quarterback : 15 , Deshone Kizer , Cleveland Browns , 2017 Most losses in a season , by a rookie starting quarterback : 15 , Deshone Kizer , Cleveland Browns ,
2017 Most consecutive losses in a season , by a starting quarterback : 15 , Deshone Kizer , Cleveland Browns , 2017 Most consecutive losses to start a season ,
by a starting quarterback : 15 , Deshone Kizer , Cleveland Browns , 2017 Most consecutive losses by a starting quarterback : 21 , Dan Pastorini , Houston Oilers
, 1972 -- 1974 Most consecutive losses by a starting quarterback , regular season , to start a career : 15 , Deshone Kizer , Cleveland Browns , 2017 Most
consecutive road losses by a starting quarterback , regular season , to start a career : 13 ,
</item 14>

<item 15>
Doug Pederson
Bills ) Adam Gase ( Miami Dolphins ) Bill Belichick ( New England Patriots ) Todd Bowles ( New York Jets ) John Harbaugh ( Baltimore Ravens ) Marvin Lewis (
Cincinnati Bengals ) Hue Jackson ( Cleveland Browns ) Mike Tomlin ( Pittsburgh Steelers ) Bill O'Brien ( Houston Texans ) Frank Reich ( Indianapolis Colts )
Doug Marrone ( Jacksonville Jaguars ) Mike Vrabel ( Tennessee Titans ) Vance Joseph ( Denver Broncos ) Andy Reid ( Kansas City Chiefs ) Anthony Lynn ( Los
Angeles Chargers ) Jon Gruden ( Oakland Raiders ) National Football Conference NFC East NFC North NFC South NFC West Jason Garrett ( Dallas Cowboys ) Pat
Shurmur ( New York Giants ) Doug Pederson ( Philadelphia Eagles ) Jay Gruden ( Washington Redskins ) Matt Nagy ( Chicago Bears ) Matt Patricia ( Detroit Lions )
Mike McCarthy ( Green Bay Packers ) Mike Zimmer ( Minnesota Vikings ) Dan Quinn ( Atlanta Falcons ) Ron Rivera ( Carolina Panthers ) Sean Payton ( New Orleans
Saints ) Dirk Koetter ( Tampa Bay Buccaneers ) Steve Wilks ( Arizona Cardinals ) Sean McVay ( Los Angeles Rams ) Kyle Shanahan ( San Francisco 49ers ) Pete
Carroll ( Seattle Seahawks ) Links to related articles Louisiana -- Monroe Warhawks starting quarterbacks Lloyd Ray ( 1951 ) Mark
</item 15>

<item 16>
NFL win–loss records
540 336 AFC North 10 San Francisco 49ers 522 450 14 . 537 1950 986 NFC West 11 Indianapolis Colts 502 441 7 . 532 1953 950 AFC South 12 Oakland Raiders 456 401
11 . 532 1960 868 AFC West 13 Pittsburgh Steelers 601 535 20 . 529 1933 1,156 AFC North 14 Kansas City Chiefs 447 409 12 . 522 1960 868 AFC West 15 Washington
Redskins 586 572 28 . 506 1932 1,186 NFC East 16 Seattle Seahawks 325 318 . 505 1976 644 NFC West 17 Cleveland Browns 462 466 10 . 498 1950 938 AFC North 18 Los
Angeles Chargers 426 431 11 . 497 1960 868 AFC West 19 Los Angeles Rams 544 554 21 . 496 1937 1,119 NFC West 20 Carolina Panthers 172 179 . 490 1995 352 NFC
South 21 Philadelphia Eagles 555 591 26 .
</item 16>

<item 17>
NFL win–loss records
490 1995 352 NFC South 21 Philadelphia Eagles 555 591 26 . 485 1933 1,172 NFC East 22 Tennessee Titans 413 449 6 . 479 1960 868 AFC South 23 Buffalo Bills 400
460 8 . 465 1960 868 AFC East 24 Detroit Lions 544 641 32 . 460 1930 1,217 NFC North 25 Cincinnati Bengals 344 408 . 458 1968 756 AFC North 26 New York Jets 392
468 8 . 456 1960 868 AFC East 27 New Orleans Saints 338 427 5 . 442 1967 770 NFC South 28 Houston Texans 106 134 0 . 442 2002 240 AFC South 29 Jacksonville
Jaguars 155 197 0 . 440 1995 352 AFC South 30 Atlanta Falcons 341 437 6 . 439 1966 784 NFC South 31 Arizona Cardinals 542 732 40 . 428 1920 1,314 NFC West 32
Tampa Bay Buccaneers 250 393 .
</item 17>

<item 18>
NFL win–loss records
389 1976 644 NFC South Playoffs ( edit ) Members of the Baltimore Ravens franchise , the team with the highest playoff win -- loss percentage , during the
Lombardi Trophy presentation following their Super Bowl XLVII victory Marvin Lewis , head coach of the Cincinnati Bengals , who have registered the lowest
playoff win - loss percentage of all time The following is a listing of all 32 current National Football League ( NFL ) teams ranked by their playoff win - loss
record percentage , accurate as of the end of Super Bowl LI . Best win -- loss record in division Team active in playoffs Rank Team Games Won Lost Pct . Last
playoff appearance Division Baltimore Ravens 23 15 8 . 652 2014 AFC North New England Patriots 51 32 19 . 627 2016 AFC East Green Bay Packers 56 34 22 . 607
2016 NFC North 4 ( tie ) Pittsburgh Steelers 60 36 24 . 600 2016 AFC North 4 ( tie ) San Francisco 49ers 50 30 20 . 600 2013 NFC West 6 Oakland Raiders 44 25 19
.
</item 18>

<item 19>
Super Bowl XXXVII
Gurley 91 Chuck Darby 92 Anthony McFarland 93 DeVone Claybrooks 94 Greg Spires 95 Ron Warner 96 Ellis Wyms 97 Simeon Rice 98 Corey Smith 99 Warren Sapp -- Onome
Ojo -- T.T. Toliver Head coach : Jon Gruden Coaches : Joe Barry Jeremy Bates Richard Bisaccia Michael Christianson Jay Gruden Monte Kiffin Richard Mann Rod
Marinelli Raheem Morris Bill Muir Johnny Parker Stan Parrish Mike Tomlin Art Valero Kirby Wilson Tampa Bay Buccaneers Founded in 1976 Based and headquartered in
Tampa , Florida Franchise Franchise Seasons History Coaches Players Expansion draft First - round draft picks Draft history Starting quarterbacks Broadcasters
Stadiums Tampa Stadium Raymond James Stadium Culture and lore Hugh Culverhouse Malcolm Glazer Tampa 2 Captain Fear Cheerleaders Snow Bowl A Triumph of the Heart
: The Ricky Bell Story Rivalries Carolina Panthers New Orleans Saints Miami Dolphins Playoff appearances ( 10 ) 1979 1981 1982 1997 1999 2000 2001 2002 2005
2007 Division championships ( 6 ) 1979 1981 1999
</item 19>

<item 20>
Monday Night Football
ESPN Wide World of Sports Complex Owners : Disney Media Networks 80 % Hearst Corporation 20 % National Football League ( 2017 ) AFC East North South West
Buffalo Bills Miami Dolphins New England Patriots New York Jets Baltimore Ravens Cincinnati Bengals Cleveland Browns Pittsburgh Steelers Houston Texans
Indianapolis Colts Jacksonville Jaguars Tennessee Titans Denver Broncos Kansas City Chiefs Los Angeles Chargers Oakland Raiders NFC East North South West Dallas
Cowboys New York Giants Philadelphia Eagles Washington Redskins Chicago Bears Detroit Lions Green Bay Packers Minnesota Vikings Atlanta Falcons Carolina
Panthers New Orleans Saints Tampa Bay Buccaneers Arizona Cardinals Los Angeles Rams San Francisco 49ers Seattle Seahawks Seasons Seasons ( by team ) Preseason
Hall of Fame Game American Bowl Regular season Kickoff game Monday Night Football International Series Thanksgiving games Christmas games Playoffs Streaks
Droughts AFC Championship NFC Championship Super Bowl champions quarterbacks Pro Bowl History League history Executive history Championship history AFL
Championship ( 1960 -- 1969 ) NFL Championship ( 1920 -- 1969 ) Playoff Bowl Other Owners Officials Properties Stadiums ( chronology ) Timeline Defunct
franchises Franchise moves and mergers Los Angeles team history Records individual team Super Bowl All time win -- loss Last undefeated Awards All - Pro Numbers
( retired ) Hall of Fame Lore Nicknames AFL Merger International Foreign players London Toronto Bills Series
</item 20>
=== END ITEM id=8804cf16a92c12a6 ===

=== ITEM id=32641a1b6fbe5552 ===
Gold sentences and facts:
Sentence 0: Third Generation ( GK Series ) Overview Production 2013 -- present Model years 2014 -- present Assembly Yorii , Japan Sumaré , Brazil Ayutthaya , Thailand Pingtung , Taiwan Karawang , Indonesia Malacca , Malaysia Guangzhou , China ( Guangqi Honda ) Celaya , Guanajuato , Mexico ( from Feb 2014 ) Tapukara , India ( from Jan 2015 ) Designer Riku Wada ( 2010 ) Body and chassis Related Honda City Honda HR - V Honda Freed Honda Shuttle Acura CDX Powertrain Engine 1.2 L L12B i - VTEC I4 petrol 1.3 L L13B Earth Dreams i - VTEC I4 1.5 L L15A I4 ( petrol ) 1.5 L L15B1 I4 ( petrol ) 1.5 L L15B Earth Dreams i - VTEC I4 1.5 L i - DTEC diesel Transmission 5 - speed manual ( China Only ) 6 - speed manual 7 - speed semi-automatic ( DCT ) CVT automatic Dimensions Wheelbase 2,530 mm ( 99.6 in ) Length 3,955 mm ( 155.7 in ) Width 1,695 mm ( 66.7 in ) Height 1,525 -- 1,550 mm ( 60.0 -- 61.0 in ) Curb weight 1,020 -- 1,080 kg ( 2,249 -- 2,381 lb ) 1,080 -- 1,170 kg ( 2,381 -- 2,579 lb ) ( Hybrid )
  Fact 0.0: The Third Generation (GK Series) has production from 2013 to the present.
  Fact 0.1: The Third Generation (GK Series) has model years from 2014 to the present.
  Fact 0.2: The Third Generation (GK Series) is assembled in Yorii, Japan.
  Fact 0.3: The Third Generation (GK Series) is assembled in Sumaré, Brazil.
  Fact 0.4: The Third Generation (GK Series) is assembled in Ayutthaya, Thailand.
  Fact 0.5: The Third Generation (GK Series) is assembled in Pingtung, Taiwan.
  Fact 0.6: The Third Generation (GK Series) is assembled in Karawang, Indonesia.
  Fact 0.7: The Third Generation (GK Series) is assembled in Malacca, Malaysia.
  Fact 0.8: The Third Generation (GK Series) is assembled in Guangzhou, China (Guangqi Honda).
  Fact 0.9: The Third Generation (GK Series) is assembled in Celaya, Guanajuato, Mexico, from February 2014.
  Fact 0.10: The Third Generation (GK Series) is assembled in Tapukara, India, from January 2015.
  Fact 0.11: The Third Generation (GK Series) was designed by Riku Wada in 2010.
  Fact 0.12: The Third Generation (GK Series) is related to the Honda City.
  Fact 0.13: The Third Generation (GK Series) is related to the Honda HR-V.
  Fact 0.14: The Third Generation (GK Series) is related to the Honda Freed.
  Fact 0.15: The Third Generation (GK Series) is related to the Honda Shuttle.
  Fact 0.16: The Third Generation (GK Series) is related to the Acura CDX.
  Fact 0.17: The Third Generation (GK Series) has a 1.2 L L12B i-VTEC I4 petrol engine.
  Fact 0.18: The Third Generation (GK Series) has a 1.3 L L13B Earth Dreams i-VTEC I4 engine.
  Fact 0.19: The Third Generation (GK Series) has a 1.5 L L15A I4 petrol engine.
  Fact 0.20: The Third Generation (GK Series) has a 1.5 L L15B1 I4 petrol engine.
  Fact 0.21: The Third Generation (GK Series) has a 1.5 L L15B Earth Dreams i-VTEC I4 engine.
  Fact 0.22: The Third Generation (GK Series) has a 1.5 L i-DTEC diesel engine.
  Fact 0.23: The 5-speed manual transmission is available in China only.
  Fact 0.24: The Third Generation (GK Series) has a 6-speed manual transmission.
  Fact 0.25: The Third Generation (GK Series) has a 7-speed semi-automatic (DCT) transmission.
  Fact 0.26: The Third Generation (GK Series) has a CVT automatic transmission.
  Fact 0.27: The Third Generation (GK Series) has a wheelbase of 2,530 mm (99.6 in).
  Fact 0.28: The Third Generation (GK Series) has a length of 3,955 mm (155.7 in).
  Fact 0.29: The Third Generation (GK Series) has a width of 1,695 mm (66.7 in).
  Fact 0.30: The Third Generation (GK Series) has a height of 1,525 to 1,550 mm (60.0 to 61.0 in).
  Fact 0.31: The Third Generation (GK Series) has a curb weight of 1,020 to 1,080 kg (2,249 to 2,381 lb).
  Fact 0.32: The hybrid version of the Third Generation (GK Series) has a curb weight of 1,080 to 1,170 kg (2,381 to 2,579 lb).

Retrieved items:
<item 1>
Honda Fit
525 -- 1,550 mm ( 60.0 -- 61.0 in ) Curb weight 1,020 -- 1,080 kg ( 2,249 -- 2,381 lb ) 1,080 -- 1,170 kg ( 2,381 -- 2,579 lb ) ( Hybrid ) The third generation
Fit retains the overall design concept of previous generations , notably the center - located fuel tank and multi-configuration interior concept , marketed as
Magic Seating . Honda 's all - new `` Global Small Car Platform '' employing ultra-high strength 780 MPa yield steel for 27 % of its bodywork -- and a shorter
overall length ( - 1.6 inches ) , longer wheelbase ( + 1.2 inch ) increased rear legroom ( + 4.8 inches ) and increased passenger volume ( + 4.9 cu ft )
compared to its previous generation . Body panels are both welded and bolted to the frame in a hybrid monocoque and spaceframe fusion -- and rear torsion beam
suspension is more compact , no longer using an anti-sway bar to maximize interior and cargo space . The HR - V shares its platform with the Fit .
</item 1>

<item 2>
Honda Fit
National Highway Traffic Safety Administration ( NHTSA ) crash test ratings . The engine is a 1.5 L ( 92 cu in ) i - VTEC 4 - cylinder with 117 horsepower at
6600 rpm mated to a five - speed manual transmission or a five - speed automatic transmission . The second generation Honda Fit went on sale in North America
around August 26 , 2008 , for the 2009 model year . It was considered the most expensive within the subcompact class when equipped as such , but was also
described as modestly priced . It was reported in September 2009 that Honda is considering producing the Fit in North America in response to the increasing
strength of the Japanese yen against the U.S. dollar . For the 2011 models , Vehicle Stability Assist , cruise control , remote entry and USB audio interface
became standard across all trim levels . In addition , the Fit Sport now comes with carpeted floor mats .
</item 2>

<item 3>
The Honda Fit, also called the Honda Jazz, is a five-door B-segment hatchback produced by Honda since 2001 and now in its third generation. It uses a
front-engine, front-wheel-drive layout, with four-wheel drive available in Japan, and is built at ten plants across eight countries. By mid-2013, global sales
approached five million. The Jazz became Honda’s best-selling model in Europe, where it earned strong owner ratings. In China, Fit hatchback sales began
</item 3>

<item 4>
The references note the Honda Jazz’s launch in India, the 2018 Fit refresh (more aggressive styling, a Sport trim and available Honda Sensing), and IIHS/NHTSA
safety information. Honda reported the Fit was Japan’s best-selling vehicle in 2002; by 2010, cumulative sales reached 1.5 million in Japan and 3.5 million
worldwide. A 2004 source covers orders for the newly introduced Fit.
</item 4>

<item 5>
The references cover Honda Fit/Jazz reviews and testing from 2004–08, second-generation details, and the addition of a 1.5-liter model. Honda began Fit
production in China in 2004 and auto exports from China in 2005. Sources discuss safety ratings, specifications, and later praise for the Fit’s value and family
suitability. External links include Honda and Wikimedia resources, recalls, electric vehicles, and company divisions and partnerships.
</item 5>

<item 6>
Honda Fit
Gawker Media . Retrieved 2008 - 03 - 19 . Jump up ^ Bell , Damon . `` The Consumer Guide to 2009 Subcompact Cars '' . Consumer Guide Automotive . HowStuffWorks
. Archived from the original on 2009 - 08 - 30 . Retrieved 2009 - 08 - 25 . The most expensive subcompact , the top - trim - level Honda Fit with an optional
navigation system , has a still - modest base price of $18,760 . Jump up ^ `` Honda Fit production could shift to Ohio '' . The Columbus Dispatch . Archived
from the original on 2013 - 01 - 21 . Retrieved 2009 - 10 - 22 . Jump up ^ `` 2011 Honda Fit Receives More Standard Features ; VSA Added to All Models '' .
theautochannel.com . Jump up ^ `` 2009 Honda Fit Review '' . JB car pages . Retrieved 2009 - 03 - 09 . Jump up ^ `` 2012 Honda Fit Receives Updates and More
Features '' ( Press release ) .
</item 6>

<item 7>
Honda Fit
The base model receives body - color exterior mirrors ( previously black ) , standard security system and new wheel covers for 2012 . Canadian trims include the
DX ( two speakers , black door handles and side mirrors ) , DX - A ( adds factory - installed air conditioning ) , LX ( adds among other things , body - colored
door handles and side mirrors , 15 - inch lightweight alloy wheels from the 2006 -- 11 Civic Hybrid and DX - G , rear spoiler , power locks and remote entry ,
two speakers for a total of four , cruise control ) , and Fit Sport ( adds USB jack and Vehicle Stability Assist ) . The Fit Sport is similar to its American
counterpart , however a navigation system is not offered as an option . There are plans to build subcompact cars , which many rumoured to be Fit , in Honda 's
new plant in Mexico . NHTSA Crash Test Ratings : Frontal Driver and Passenger : Side Driver Impact : Side Rear Passenger Impact : Rollover : Brazil The Sumare -
built new Fit was introduced in October 2008 in Brazil at the Sao Paulo Auto Show .
</item 7>

<item 8>
The Honda Fit is categorized as a Honda vehicle introduced in 2001, spanning the 2000s and 2010s. Categories include mini MPVs, subcompact cars, hatchbacks,
hybrids, battery-electric vehicles, and front- or all-wheel-drive cars, including models with CVT transmissions. The Wikipedia page was last edited April 11,
2018, and notes several unsourced statements.
</item 8>

<item 9>
The second-generation Honda Fit debuted in 2007, won Japan’s Car of the Year, and grew wider and longer while retaining its height and increasing interior
headroom. Engines included 1.3L and 1.5L petrol I4s, with manual, automatic, or Japan-only CVT transmissions. Its hybrid used the Insight’s low-cost,
lightweight drivetrain and center fuel tank, prioritizing interior versatility. The third generation retained the center tank and Magic Seat, while its new
</item 9>

<item 10>
The references describe the Honda Fit’s safety equipment, pricing, popularity, production, and model-year updates. Reports noted possible safety-feature
reductions tied to rebates, strong dealer demand, and 2008 sales results. The Fit was praised among subcompacts and included in a “10Best Cars” list; a top-trim
2009 model with navigation cost $18,760. Honda considered shifting production to Ohio, added Vehicle Stability Assist as standard on all 2011 models, and
announced
</item 10>

<item 11>
Honda Fit
Retrieved 2009 - 12 - 11 . Jump up ^ James Healey ( Feb 28 , 2011 ) . `` Consumer Reports lauds Honda Fit for value , rips Jeep Wrangler '' . USA Today . Jump
up ^ `` Honda Fit tops list of best value cars '' . The Boston Globe . Mar 25 , 2012 . Archived from the original on July 9 , 2012 . Jump up ^ `` 2012 Best Cars
for Families Awards '' . U.S. News Rankings and Reviews . Retrieved 2012 - 04 - 01 . External links ( edit ) Look up fit in Wiktionary , the free dictionary .
Wikimedia Commons has media related to Honda Fit , Honda Jazz and Honda Fit EV . Fit / Jazz at Honda Worldwide Honda Electric Vehicles Honda Fit Hybrid video at
Honda World site Honda recalls since 1977 Honda Motor Company Divisions and subsidiaries Acura American Honda Honda Canada Canada Manufacturing Aircraft
Performance Development India Motorcycles Racing F1 Taiwan China ( 65 % ) UK Joint ventures and shareholdings Bangladesh Honda Private Limited ( 70 % ) Dongfeng
Honda ( 50 % ) GE Honda Aero
</item 11>

<item 12>
Honda Fit
It was also launched in Indonesia on July 26 . Front Rear Safety ( edit ) IIHS scores Category Rating Moderate overlap frontal offset Good Small overlap frontal
offset Acceptable Side impact Good Roof strength Good Vehicle structure rated `` Acceptable '' Strength - to - weight ratio : 6.13 + 2015 Fit NHTSA scores
Overall : Frontal Driver : Frontal Passenger : Side Driver : Side Passenger : Side Pole Driver : Rollover : / 14.7 % Honda Fit Hybrid Sales ( edit ) Japanese
sales of the first generation Fit greatly exceeded the original monthly sales target of 8,000 units on debut . By December 2001 , it had outsold the Toyota
Corolla , and ranked first in sales for nine out of twelve months in 2002 . With a total sales of 250,790 for the year of 2002 , it became the best - selling
vehicle in Japan , which is a first for a Honda model . By September 2003 , a little more than two years after the car was first sold , Fit reached 500,000
sales in Japanese market .
</item 12>

<item 13>
The Honda Fit debuted in Japan in June 2001 and won Japan’s Car of the Year award. Its listed production sites include Santa Rosa, Guangzhou and Sumaré; later
sites include Celaya and Tapukara. Designers listed are Mitsuhiro Honda (1999) and Riku Wada (2010). Petrol engines range from 1.2 to 1.5 L, with a later 1.5 L
diesel option; transmissions include manual, automatic
</item 13>

<item 14>
Honda Fit
3 L L13A I4 ( petrol ) 1.5 L L15A I4 ( petrol ) Transmission 5 - speed manual 6 - speed manual 5 - speed automatic CVT automatic ( Japan ) Dimensions Wheelbase
2,500 mm ( 98.4 in ) Length 3,985 mm ( 156.9 in ) ( 2009 -- 11 ) 4,100 mm ( 161.4 in ) ( 2012 -- 13 ) 4,410 mm ( 173.6 in ) ( Fit Shuttle ) Width 1,695 mm (
66.7 in ) Height 1,525 mm ( 60.0 in ) 1,540 mm ( 60.6 in ) ( Fit Shuttle ) Curb weight 1,070 kg ( 2,359 lb ) The second generation Fit debuted on 17 October
2007 at the Tokyo Motor Show . At its introduction in 2007 , it won the Car of the Year Japan Award for the second time . The vehicle offered a longer wheelbase
than its predecessor and is wider and longer overall . Overall height is unchanged , while interior height increased by . 3 in .
</item 14>

<item 15>
Honda Fit
Retrieved 2010 - 01 - 20 . Jump up ^ `` Honda Adds a 1.5 L Model to the Popular `` Fit '' Small Car Line - up `` . Honda . 2002 - 09 - 12 . Archived from the
original on 2016 - 03 - 02 . Retrieved 2010 - 01 - 20 . Jump up ^ `` Top Gear Survey 2006 - Honda Jazz '' . Archived from the original on 2007 - 10 - 11 .
Retrieved 2008 - 01 - 14 . Jump up ^ `` Honda Begins Production of `` Fit '' Hatchback in China `` . Honda . 2004 - 09 - 13 . Archived from the original on 2016
- 03 - 02 . Retrieved 2010 - 01 - 20 . Jump up ^ `` 2008 Honda Fit Review '' . JB car pages . Retrieved 2009 - 03 - 09 . Jump up ^ Chris Vander Doelen , Windsor
Star ( April 5 , 2007 ) .
</item 15>

<item 16>
Honda Fit
Indonesia Santa Rosa , Philippines Guangzhou , China ( Guangqi Honda ) Sumaré , Brazil ( Honda Brazil ) Designer Mitsuhiro Honda ( 1999 ) Body and chassis
Related Honda Airwave Honda City / Fit Aria Powertrain Engine 1.2 L L12A I4 ( petrol ) 1.3 L L13A I4 ( petrol ) 1.5 L L15A I4 ( petrol ) Transmission 5 - speed
manual 5 - speed automatic CVT automatic Dimensions Wheelbase 2,450 mm ( 96.5 in ) Length 3,845 mm ( 151.4 in ) ( Worldwide ) 4,000 mm ( 157.4 in ) ( U.S. &
Canada ) Width 1,675 mm ( 65.9 in ) Height 1,525 mm ( 60.0 in ) Curb weight 1,084 kg ( 2,390 lb ) The Honda Fit debuted in June 2001 in Japan and immediately
became a big hit . At its introduction in 2001 , it won the Car of the Year Japan Award .
</item 16>

<item 17>
The references cover 2008 and 2009 Honda Fit specifications, an Edmunds first drive of the 2009 Fit, Honda’s 2012 goal to nearly double car sales in four years,
and Bloomberg’s 2010 report on the Fit Hybrid and possible overseas production.
</item 17>

<item 18>
Honda Fit
A total of 56,432 Fits were sold in the United States in 2007 . The 2008 Honda Fit was largely unchanged from the 2007 with the exception of the TPMS and new
windshield wipers that abandon the large rubber blade design to a more traditional rigid plastic with thin rubber blade design . MSRP was also increased by
roughly US $100 . Total sales in the United States for the year were 79,794 , an increase of almost 41 % over previous year . Reception Honda marketed the Fit
as `` Small is the New Big '' . Car and Driver magazine described that `` ( n ) ot only is it endowed with an impressive array of standard features and an
upscale interior , but its dynamics rival the responses of cars with much fancier pedigrees and price tags . '' The magazine even cited its lane - change number
of 71.4 mph edged the best run by a Ferrari F430 Spider F1 tested . And the car was included in Car and Driver 's 10 Best Lists for three times . In May 2006 ,
Fit was placed first in a Car and Driver comparison of seven economy cars that included Nissan Versa and Toyota Yaris .
</item 18>

<item 19>
Honda Fit
In addition , the Fit Sport now comes with carpeted floor mats . As of the 2011 model year , the base Fit comes with a remote entry , 15 - inch wheels with
covers , power windows , power locks , cruise control , a tilt and telescoping steering wheel , a 160 - watt AM / FM / CD audio system with four speakers , a
USB audio interface , a 12 - volt power outlet , and other features . The Fit Sport adds a ground appearance package , 16 - inch ( 410 mm ) alloy wheels ,
paddle shifters , a navigation system , a security system , fog lights , chrome exhaust finisher , a leather - wrapped steering wheel , steering wheel - mounted
audio controls , floor mats , a 6 - speaker AM / FM / CD audio system , and other features . 2010 Honda Fit Sport 2012 Honda Fit Sport ( US ) For 2012 , the Fit
features revised floor , front fenders , A-pillars , and front corner - window glass . The Fit Sport features a revised grille , dark `` machined surface ''
finish alloy wheels , a black monochrome theme interior with chrome accents .
</item 19>

<item 20>
The Honda Fit launched in the U.S. and Canada in April 2006 as a 2007 model, replacing North America’s Civic hatchback. Safety equipment included power windows,
side and curtain airbags, and ABS; North American models had larger bumpers and a longer front end. All trims used a 109-hp 1.5-liter engine with a five-speed
manual or optional five-speed automatic; Sport automatics added paddle shifters. U.S. sales rose from
</item 20>
=== END ITEM id=32641a1b6fbe5552 ===
